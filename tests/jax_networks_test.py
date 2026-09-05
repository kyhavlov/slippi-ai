import unittest

import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx

from slippi_ai.jax import jax_utils, networks


class LstmTest(unittest.TestCase):
  def test_combined_gates_and_batched_projection_preserve_recurrence(self):
    reference = networks.RecurrentWrapper(
        nnx.LSTMCell(8, 16, rngs=nnx.Rngs(7)), 8, 16)
    candidate = networks.LSTM(nnx.Rngs(9), 8, 16)
    jax_utils.set_module_state(
        candidate._core, jax_utils.get_module_state(reference._core))
    inputs = jax.random.normal(jax.random.key(3), (37, 4, 8)) / 3
    resets = jax.random.uniform(jax.random.key(4), (37, 4)) < .1
    carry = (jnp.full((4, 16), .25), jnp.full((4, 16), -.1))

    for dtype, remat in ((jnp.float32, False), (jnp.float16, False), (jnp.float16, True)):
      reference._remat = candidate._remat = remat
      initial = jax.tree.map(lambda x: x.astype(dtype), carry)
      run = nnx.jit(jax_utils.with_compute_dtype(
          lambda model, x, r, h: model.unroll(x, r, h), dtype))
      expected = run(reference, inputs, resets, initial)
      actual = run(candidate, inputs, resets, initial)
      self.assertEqual(actual[0].dtype, dtype)
      tolerance = 1e-5 if dtype == jnp.float32 else .003
      jax.tree.map(lambda a, b: np.testing.assert_allclose(
          a, b, rtol=tolerance, atol=tolerance), expected, actual)

      def loss(model, x, r, h):
        outputs, state = model.unroll(x.astype(dtype), r, h)
        return sum(jnp.square(v.astype(jnp.float32)).mean()
                   for v in (outputs, *state))

      gradient = nnx.jit(nnx.grad(jax_utils.with_compute_dtype(loss, dtype)))
      expected_grad = gradient(reference, inputs, resets, initial)
      actual_grad = gradient(candidate, inputs, resets, initial)
      for a, b in zip(jax.tree.leaves(expected_grad), jax.tree.leaves(actual_grad), strict=True):
        np.testing.assert_allclose(a, b, rtol=tolerance, atol=tolerance / 10)


if __name__ == '__main__':
  unittest.main()
