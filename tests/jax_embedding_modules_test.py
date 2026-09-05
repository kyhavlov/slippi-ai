import unittest

import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx

from slippi_ai.jax import embed, jax_utils, networks


class EmbeddingModulesTest(unittest.TestCase):
  def test_item_weights_follow_nnx_transforms_and_receive_gradients(self):
    config = embed.EmbedConfig(items=embed.ItemsConfig(type=embed.ItemsType.MLP))
    model = networks.SimpleEmbedModule(
        networks.Embeddings.init(config, 1, rngs=nnx.Rngs(3)))
    inputs = jax.tree.map(jnp.asarray, model.dummy((4,)))
    fields = model._embed_game.embedding
    offset = sum(op.size for name, op in fields if name != 'items')
    item_size = config.items.mlp_sizes[-1]

    for dtype in (jnp.float32, jnp.float16):
      transformed = jax_utils.cast_params_to_dtype(model, dtype)
      item = transformed._embedding_modules[0]
      expected = nnx.jit(lambda m, x: m(x))(item, inputs.state.items.item_0)
      run = nnx.jit(lambda m, x: m(x))
      output = run(transformed, inputs)
      np.testing.assert_array_equal(output[..., offset:offset + item_size], expected)

      before = np.asarray(output).copy()
      item._mlp.layers[-2].bias[...] += jnp.asarray(1, dtype)
      after = np.asarray(run(transformed, inputs))
      self.assertFalse(np.array_equal(before, after))

      @nnx.jit
      @nnx.grad
      def gradient(m, x):
        return jnp.square(m(x).astype(jnp.float32)).mean()

      grads = jax.tree.leaves(gradient(transformed, inputs))
      self.assertTrue(all(np.isfinite(g).all() and np.linalg.norm(g) > 0 for g in grads))


if __name__ == '__main__':
  unittest.main()
