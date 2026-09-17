import unittest

import jax
import jax.numpy as jnp
import numpy as np
import optax

from slippi_ai.jax import optimizers, policy_learner


class OptimizersTest(unittest.TestCase):
  def test_cautious_decay_selects_adam_direction_and_excludes_vectors(self):
    params = {
        'kernel': jnp.array([[2., -2., 2., -2., 0.]]),
        'bias': jnp.array([2., -2.]),
        'scale': jnp.array([1., 1.]),
    }
    first_grads = {
        'kernel': jnp.array([[10., 10., -10., -10., 0.]]),
        'bias': jnp.array([10., -10.]),
        'scale': jnp.ones(2),
    }
    # The second gradient reverses sign; momentum still points the old way.
    second_grads = jax.tree.map(lambda g: -g * .01, first_grads)
    adam = optax.adam(.1)
    cwd = optimizers.adamw(.1, weight_decay=.2, cautious=True)
    adam_state, cwd_state = adam.init(params), cwd.init(params)
    for grads in (first_grads, second_grads):
      adam_updates, adam_state = jax.jit(adam.update)(grads, adam_state, params)
      updates, cwd_state = jax.jit(cwd.update)(grads, cwd_state, params)
      # Adam returns signed parameter increments (already multiplied by -lr).
      expected_decay = np.array([[-.04, 0., 0., .04, 0.]])
      np.testing.assert_allclose(
          updates['kernel'] - adam_updates['kernel'], expected_decay, atol=2e-8)
      np.testing.assert_array_equal(updates['bias'], adam_updates['bias'])
      np.testing.assert_array_equal(updates['scale'], adam_updates['scale'])
      jax.tree.map(np.testing.assert_array_equal, cwd_state[0], adam_state[0])

  def test_vanilla_matches_masked_optax_adamw_with_cosine_and_nesterov(self):
    initial = {'kernel': jnp.array([[2., -2.]]), 'bias': jnp.array([1., -1.])}
    schedule = optax.cosine_decay_schedule(.02, 3, alpha=.25)
    for nesterov in (False, True):
      with self.subTest(nesterov=nesterov):
        actual = optimizers.adamw(schedule, weight_decay=.1, nesterov=nesterov)
        reference = optax.adamw(schedule, weight_decay=.1, nesterov=nesterov,
                                mask={'kernel': True, 'bias': False})
        params = initial
        state, ref_state = actual.init(params), reference.init(params)
        for step in range(6):
          grads = jax.tree.map(lambda p: jnp.full_like(p, (-1.) ** step), params)
          updates, state = jax.jit(actual.update)(grads, state, params)
          expected, ref_state = reference.update(grads, ref_state, params)
          jax.tree.map(lambda a, b: np.testing.assert_allclose(a, b, atol=1e-8),
                       updates, expected)
          params = optax.apply_updates(params, updates)

  def test_zero_coefficient_matches_adam_with_cautious_enabled(self):
    params = {'kernel': jnp.array([[1., -1.]]), 'bias': jnp.ones(2)}
    grads = jax.tree.map(jnp.ones_like, params)
    actual = optimizers.adamw(.01, cautious=True)
    expected = optax.adam(.01)
    actual_updates, _ = actual.update(grads, actual.init(params), params)
    expected_updates, _ = expected.update(grads, expected.init(params), params)
    jax.tree.map(np.testing.assert_array_equal, actual_updates, expected_updates)

  def test_invalid_decay_rejected(self):
    for value in (-1., float('inf'), float('nan')):
      with self.subTest(value=value), self.assertRaisesRegex(ValueError, 'weight_decay'):
        policy_learner.LearnerConfig(weight_decay=value)


if __name__ == '__main__':
  unittest.main()
