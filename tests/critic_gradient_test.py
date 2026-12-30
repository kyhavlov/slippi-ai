import unittest

from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np

from slippi_ai.jax import offline_rl


class CriticGradientTest(unittest.TestCase):
  def test_trunk_gradient_scaling_preserves_values_and_head_gradients(self):
    x = jax.random.normal(jax.random.key(1), (4, 2, 16))
    target = jnp.array([[0.5, -0.3]] * 4)
    def loss(head, features):
      value = head(features)
      return jnp.square(value - target).mean(), value

    def run(scale):
      net = offline_rl.ValueHead(16, nnx.Rngs(3), scale)
      (_, value), (dhead, dx) = nnx.value_and_grad(loss, argnums=(0, 1), has_aux=True)(net,x)
      return value, dhead, dx

    y1, head1, dx1 = run(1.)
    self.assertGreater(float(jnp.linalg.norm(dx1)), 0.)
    for alpha in [0., .1]:
      y2, head2, dx2 = run(alpha)
      np.testing.assert_array_equal(y1, y2)
      jax.tree.map(np.testing.assert_array_equal, head1, head2)
      np.testing.assert_allclose(dx2, alpha*dx1, rtol=1e-5, atol=1e-8)

  def test_action_weight_cannot_train_critic_even_at_full_scale(self):
    model = offline_rl.ValueHead(8, nnx.Rngs(0), 1.)
    def actor(h):
      valid = jnp.ones((1, 6, 2), bool)
      action, _ = offline_rl.awr_objective(
          jnp.arange(12.).reshape(valid.shape), valid, model(h), jnp.array([[1., -1.]]), True)
      return action.sum()
    np.testing.assert_array_equal(jax.grad(actor)(jnp.ones((1, 2, 8))), 0.)
    with self.assertRaises(ValueError):
      offline_rl.ValueHead(8, nnx.Rngs(0), -1.)


if __name__ == '__main__':
  unittest.main()
