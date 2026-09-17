import unittest

import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx

from slippi_ai.jax import controller_heads, embed, jax_utils


class DecoderTest(unittest.TestCase):
  def test_independent_head_samples_with_nnx_rng_stream(self):
    head = controller_heads.Independent(nnx.Rngs(0), 4, embed.EmbedConfig().make_controller_embedding())
    previous = head.controller_embedding.dummy((2,))
    rngs = nnx.Rngs(1)
    result = nnx.jit(lambda model, rng: model.sample(rng, jnp.zeros((2, 4)), previous))(head, rngs)
    self.assertEqual(result.controller_state.buttons.A.shape, (2,))
    self.assertTrue(all(np.isfinite(x).all() for x in jax.tree.leaves(result.logits)))

  def test_repeated_controller_values_have_correct_fp16_gradients(self):
    component = controller_heads.AutoRegressiveComponent(
        nnx.Rngs(0), embed.OneHotEmbedding('test', 17), residual_size=8)
    weights = jnp.arange(17 * 8, dtype=jnp.float32).reshape(17, 8) / 128
    component.decoder.kernel[...] = weights
    component.decoder.bias[...] = jnp.arange(8, dtype=jnp.float32) / 8
    samples = jnp.zeros(32768, dtype=jnp.int32)

    for dtype in (jnp.float32, jnp.float16):
      compute = jax_utils.cast_params_to_dtype(component, dtype)
      output = nnx.jit(type(component)._decoder_update)(compute, samples)
      expected = np.broadcast_to(
          np.asarray(weights[0] + component.decoder.bias[...]), output.shape)
      np.testing.assert_array_equal(output, expected)

      @nnx.jit
      @nnx.grad
      def gradient(module):
        output = jax_utils.with_compute_dtype(
            type(component)._decoder_update, dtype)(module, samples)
        return output.astype(jnp.float32).sum() / 32

      grads = gradient(component)
      expected_gradient = np.zeros((17, 8), dtype=np.float32)
      expected_gradient[0] = 1024
      np.testing.assert_array_equal(grads.decoder.kernel[...], expected_gradient)
      np.testing.assert_array_equal(grads.decoder.bias[...], np.full(8, 1024))


if __name__ == '__main__':
  unittest.main()
