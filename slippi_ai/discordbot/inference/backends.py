"""Backend runners shared by sessions; recurrent and random state stays explicit."""

import functools
from typing import Any, NamedTuple

import numpy as np


class RunnerState(NamedTuple):
    previous_controller: Any
    hidden_state: Any
    rng: Any = None


class TensorFlowRunner:
    backend = 'tf'
    compute_dtype = 'float32'

    def __init__(self, state, batch_size, temperature, compile, jit_compile):
        from slippi_ai import eval_lib, saving

        self.policy = saving.load_policy_from_state(state)
        self.batch_size = batch_size
        self.embedding = self.policy.controller_embedding
        self.agent = eval_lib.BasicAgent(
            policy=self.policy, batch_size=batch_size, name_code=0,
            sample_kwargs={'temperature': temperature}, compile=compile,
            jit_compile=jit_compile, run_on_cpu=False)

    def warmup(self):
        self.agent.warmup()

    def initial_state(self, seed):
        from slippi_ai import eval_lib

        initial = eval_lib.dummy_sample_outputs(self.embedding, [self.batch_size])
        return RunnerState(initial.controller_state,
                           self.policy.initial_state(self.batch_size))

    def decode(self, state):
        from slippi_ai import utils

        return self.embedding.decode(utils.map_single_structure(
            np.asarray, state.previous_controller))

    def step(self, game, state, names, needs_reset):
        from slippi_ai import embed

        state_action = embed.StateAction(
            self.policy.embed_game.from_state(game),
            state.previous_controller, names)
        outputs, hidden = self.agent._sample(
            state_action, state.hidden_state, needs_reset)
        return RunnerState(outputs.controller_state, hidden)


class JaxRunner:
    backend = 'jax'
    compute_dtype = 'float16'

    def __init__(self, state, batch_size, temperature, compile, jit_compile):
        import jax
        import jax.numpy as jnp
        from flax import nnx
        from slippi_ai import data
        from slippi_ai.jax import jax_utils, tf_checkpoint

        self.policy = tf_checkpoint.load_policy_from_tf_state(state)
        self.batch_size = batch_size
        self.embedding = self.policy.controller_head.controller_embedding

        def sample(policy, game, state, names, needs_reset):
            key, sample_key = jax.random.split(state.rng)
            outputs, hidden = policy.sample(
                nnx.Rngs(sample_key),
                data.StateAction(game, state.previous_controller, names),
                state.hidden_state, needs_reset, temperature=temperature)
            return RunnerState(outputs.controller_state, hidden, key)

        sample = jax_utils.with_compute_dtype(sample, jnp.float16)
        # Cache the model graph once instead of rebuilding Python graph state each frame.
        self.sample = (nnx.cached_partial(nnx.jit(sample), self.policy) if compile
                       else functools.partial(sample, self.policy))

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
