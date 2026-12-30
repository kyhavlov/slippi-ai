"""JAX policy runner shared by sessions; recurrent and random state stays explicit."""

import functools
from typing import Any, NamedTuple

import numpy as np


class RunnerState(NamedTuple):
    previous_controller: Any
    hidden_state: Any
    rng: Any = None


class PolicyRunner:
    backend = 'jax'
    compute_dtype = 'float16'

    def __init__(self, state, batch_size, temperature, compile):
        import jax
        import jax.numpy as jnp
        from flax import nnx
        from slippi_ai import data
        from slippi_ai.jax import jax_utils, saving

        self.policy = jax_utils.cast_params_to_dtype(
            saving.load_policy_from_state(state), jnp.float16)
        self.batch_size = batch_size
        self.embedding = self.policy.controller_head.controller_embedding

        def sample(policy, game, state, names, needs_reset):
            key, sample_key = jax.random.split(state.rng)
            outputs, hidden = policy.sample(
                nnx.Rngs(sample_key),
                data.StateAction(game, state.previous_controller, names),
                state.hidden_state, needs_reset, temperature=temperature)
            return RunnerState(outputs.controller_state, hidden, key)

        # Cache the policy graph and pack observations before transferring them to JAX.
        self.sample = (
            nnx.cached_partial(jax_utils.packed_nnx_jit(sample, (1,)), self.policy)
            if compile else functools.partial(sample, self.policy)
        )

    def warmup(self):
        state = self.initial_state(0)
        game = self.policy.network.dummy((self.batch_size,)).state
        self.decode(self.step(game, state, np.zeros(self.batch_size, np.int32),
                              np.ones(self.batch_size, np.bool_)))

    def initial_state(self, seed):
        import jax
        import jax.numpy as jnp
        from slippi_ai.jax import jax_utils

        return RunnerState(
            self.policy.controller_head.dummy_controller([self.batch_size]),
            jax_utils.cast_floats_to_dtype(
                self.policy.initial_state(self.batch_size), jnp.float16),
            jax.random.key(seed))

    def decode(self, state):
        import jax

        return self.embedding.decode(jax.tree.map(np.asarray, state.previous_controller))

    def step(self, game, state, names, needs_reset):
        return self.sample(self.policy.network.encode_game(game), state, names, needs_reset)
