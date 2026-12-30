"""Per-input AWR invariants, independent of the training set."""
import unittest
import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx
from slippi_ai import offline_returns as ret
from slippi_ai.action_space.custom_v1 import ControllerV1
from slippi_ai.jax.experimental import keygap, multi_awr


class MultiAwrTest(unittest.TestCase):
  def test_complete_censored_and_anchor(self):
    gamma = .5**(1/480)
    rng = np.random.default_rng(81)
    for length in (35, 84, 201, 585, 1350):
      rewards = rng.normal(size=length) * .2
      rewards[23:25] = (10., 1.)
      suffix = ret.full_returns(rewards, gamma)
      for terminal in (False, True):
        frames = np.arange(24,192)
        expected = np.array([
            [sum(x*gamma**j for j,x in enumerate(rewards[t:t+h]))
             if terminal or t+h<=length else np.nan for h in ret.AWR_HORIZONS]
            for t in frames])
        actual = ret.timed_returns(suffix, frames, gamma, terminal=terminal)
        np.testing.assert_allclose(actual, expected, rtol=2e-6, atol=2e-6)
        if terminal:
          labels = ret.frame_labels(None, np.arange(5,168,6), 18, None,
                                    (rewards,suffix), None, gamma, False)
          np.testing.assert_array_equal(labels, actual)

  def test_stock_share_team_and_terminal(self):
    count = 100
    stocks = [np.ones((2,count),int), np.ones((1,count),int)]
    stocks[0][0,30:]=0
    stocks[0][1,:30]=2
    stocks[0][1,30:]=2
    stocks[0][1,45:]=1
    stocks[0][0,45:]=1
    stocks[1][:,90:]=0
    observed=[np.ones_like(s,bool) for s in stocks]
    observed[0][0,31:45]=False
    percents=[np.zeros(s.shape) for s in stocks]
    percents[1][0,24:]=24
    e=ret.reward_events(percents, stocks, observed, terminal_row=90)
    r=ret.RewardWeights(1/120,1,50/120).apply(e)
    self.assertEqual(r[45],0)
    np.testing.assert_allclose(r[[24,30,90]], [.2,-1,1+50/120])
    t=ret.frame_labels(None,[5],18,None,(r,ret.full_returns(r,1)),None,1,False)
    np.testing.assert_allclose(t[0]*1.2,[-.96,.74,.74,.74],atol=2e-6)
    np.testing.assert_allclose(t[1,0],-1.,atol=1e-6)

  def test_prefix_and_trunk_gradient(self):
    x=jnp.ones((2,1,16))
    a=ControllerV1(buttons=jnp.ones((36,1),int),main_stick=jnp.ones((36,1),int))
    h=multi_awr.Head(16,.1,nnx.Rngs(3))
    v=h(x,a)
    for t in (24,25,28,29,30,35):
      altered=h(x,a._replace(buttons=a.buttons.at[t:].set(0)))
      np.testing.assert_array_equal(v[:t-23],altered[:t-23])
      if t<35:self.assertGreater(float(jnp.max(abs(v[t-23]-altered[t-23]))),1e-6)
    def grad():return jax.grad(lambda z:h(z,a).sum())(x)
    scaled=grad()
    h.trunk_gradient_scale=1.
    np.testing.assert_allclose(scaled*10,grad(),atol=2e-6)
    self.assertTrue(np.any(scaled))

  def test_missing_moments_and_joint_normalization(self):
    target=jnp.array([[[-2.,2.,jnp.nan,0.]], [[jnp.nan]*4], [[0.]*4], [[4.,4.,jnp.nan,4.]]])
    valid=jnp.array([[1],[1],[0],[1]],bool)
    prior=jnp.array([[0.]*4,[1.]*4])
    def calc(value,active=True):
      return multi_awr.objective(value,target,valid,prior,active)
    z=jnp.zeros_like(target)
    m=calc(z)
    np.testing.assert_allclose(m['next_moments'].T,[[.012,.036,0,.024],
        [.99+.01*(2.4**2+4.8**2)/2]*2+[1.,.99+.01*4.8**2/2]],atol=1e-6)
    self.assertTrue(np.isfinite(m['value_loss']).all())
    np.testing.assert_array_equal(calc(z,False)['weight'],1.)
    self.assertEqual(float(m['weight'][1,0]),1.)
    np.testing.assert_array_equal(jax.grad(lambda v:calc(v)['weight'].sum())(z),0)
    np.testing.assert_array_equal(jax.grad(lambda v:calc(v)['value_loss'].sum())(z)[1],0)
    gap=jnp.arange(4.,dtype=float)[:,None]
    metrics=dict(awr=m, action_valid=valid)
    result=keygap.weight_actions(jnp.ones_like(gap),metrics,gap,6,alpha=jnp.array(1.))
    raw=np.array([float(m['weight'][0,0])*.6,.6+2.4*.5**5,0.,5.])
    np.testing.assert_allclose(result[:,0],raw*3/raw.sum(),rtol=1e-6)
    np.testing.assert_array_equal(metrics['awr']['capped'][:,0],[0,0,0,1])
