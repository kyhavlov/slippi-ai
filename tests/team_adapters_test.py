import dataclasses
import unittest

from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np

from slippi_ai.jax import jax_utils, saving, tf_checkpoint
from tests.offline_imitation_test import config_for


class TeamAdaptersTest(unittest.TestCase):
  def test_adapters_are_team_only_and_match_recurrent_execution(self):
    cfg = config_for(awr=True)
    cfg.network['tx_like']['num_layers'] = 3
    base = saving.policy_from_config_dict(dataclasses.asdict(cfg))
    cfg.policy.doubles_adapter_width = 8
    config = dataclasses.asdict(cfg)
    model = saving.policy_from_config_dict(config)
    net = model.network
    sa = net.dummy((5, 2))
    sa = sa._replace(state=sa.state._replace(
        is_teams=np.broadcast_to(np.array([False, True]), (5, 2))))
    reset = np.zeros((5,2), bool)
    start = net.initial_state(2, nnx.Rngs(0))
    expected = base.network.unroll(sa, reset, start)[0]
    np.testing.assert_array_equal(expected, net.unroll(sa, reset, start)[0])
    # Vary all three adapters. No change is allowed on the singles lane.
    for block in net.team_adapters:
      block.up.kernel[...] = jax.random.normal(jax.random.key(30), block.up.kernel.shape) * .5
    out, end = net.unroll(sa, reset, start)
    np.testing.assert_array_equal(out[:, 0], expected[:, 0])
    self.assertGreater(float(jnp.linalg.norm(out[:, 1]-expected[:, 1])), 0.)
    y, _ = net.scan(sa, reset, start)
    np.testing.assert_allclose(out, y, atol=2e-6)
    carry = start
    for i in range(5):
      x, carry = net.step(jax.tree.map(lambda a: a[i], sa), carry)
      np.testing.assert_allclose(out[i], x, atol=2e-6)
    jax.tree.map(lambda x,y: np.testing.assert_allclose(x,y,atol=2e-6), end, carry)
    state = dict(config=config, state={'policy':jax_utils.get_module_state(model)})
    restored = tf_checkpoint.load_policy_from_tf_state(state)
    np.testing.assert_array_equal(out, restored.network.unroll(sa, reset, start)[0])
    grad = nnx.grad(lambda n: n.unroll(sa, reset, start)[0][:, 0].sum())(net)
    for v in jax.tree.leaves(grad['team_adapters']):
      np.testing.assert_array_equal(v, 0.)


if __name__ == '__main__':
  unittest.main()
