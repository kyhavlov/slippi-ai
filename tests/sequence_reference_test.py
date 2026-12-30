"""Offline code labels, causality, opponent exchange and opposed reference folds."""
import unittest
import jax
import jax.numpy as jnp
import numpy as np

from slippi_ai.jax.experimental import sequence_data as sd, sequence_reference as sr


def sample():
  rng = np.random.default_rng(185)
  controls = rng.normal(0,.55,(8,119,13)).astype('f')
  players = rng.normal(0,.5,(8,14,4,21)).astype('f')
  players[...,2] = 3
  return sd.Window(np.ones((8,108),bool),controls,np.ones((8,84),bool),players,
                   np.full(8,32), np.arange(8),np.arange(8))


class SequenceReferenceTest(unittest.TestCase):
  def test_sliding_controls(self):
    x = jnp.broadcast_to(jnp.arange(119)[None,:,None], (1,119,13))
    h, y = sr.history(x), sr.targets(x)
    np.testing.assert_array_equal(h[0,0,::13],np.arange(6,24))
    np.testing.assert_array_equal(h[0,5,::13],np.arange(11,29))
    np.testing.assert_array_equal(y[0,-1,::13],np.arange(107,119))
    np.testing.assert_array_equal(y[0,1,::13],np.arange(25,37))

  def test_no_leak_and_order(self):
    b=sample()
    params=jax.tree.map(lambda x:x[0],sr.init())
    def predict(b):
      return sr.predict(params,b.controls,b.players,b.stage)
    h,f=predict(b)
    x=b.players.copy()
    x[:,1:,:,:]+=80.
    a,c=predict(b._replace(players=x))
    np.testing.assert_array_equal(h,a)
    np.testing.assert_array_equal(f[:,:6],c[:,:6])
    self.assertGreater(float(jnp.abs(f[:,6]-c[:,6]).max()),.001)
    u=b.controls.copy()
    u[:,29:]=.5
    a,c=predict(b._replace(controls=u))
    np.testing.assert_array_equal(h[:,:6],a[:,:6])
    np.testing.assert_array_equal(f[:,:6],c[:,:6])
    self.assertGreater(float(jnp.abs(h[:,6]-a[:,6]).max()),.001)
    _,swapped=predict(b._replace(players=b.players[:,:,[0,1,3,2]]))
    np.testing.assert_allclose(swapped,f,atol=1e-6)

  def test_cross_fit_sign_and_gradient(self):
    b=sample()
    p=sr.init()
    centers=sr.targets(jnp.asarray(b.controls)).reshape(-1,156)[:128]
    f=np.asarray(sr.fold(b.game))
    self.assertEqual(set(f),{0,1})
    optimizer=sr.optimizer(64)
    update=sr.trainer(optimizer)
    state=optimizer.init(p)
    # Repeated parent IDs train just one pair of models.
    parent=b._replace(game=np.full_like(b.game,b.game[0]))
    q,s,metrics=update(p,state,centers,parent)
    q,s,metrics=update(q,s,centers,parent)
    self.assertTrue(np.isfinite(metrics).all())
    # AdamW decay applies even to the fold without examples. Vary the
    # entire source half at fixed optimizer steps to isolate data dependence.
    different=parent._replace(controls=-parent.controls,players=parent.players*.5)
    r,other,_=update(p,state,centers,different)
    r,other,_=update(r,other,centers,different)
    for old,new in zip(jax.tree.leaves(r),jax.tree.leaves(q),strict=True):
      np.testing.assert_array_equal(old[1-f[0]],new[1-f[0]])
    self.assertGreater(np.linalg.norm(np.asarray(q[1]['output'][0]-r[1]['output'][0])),0)
    old=sr.score(r,centers,parent)[0]
    new=sr.score(q,centers,parent)[0]
    np.testing.assert_array_equal(old,new)
    gap,code,stats=sr.score(q,centers,b)
    self.assertTrue(np.isfinite(gap).all())
    self.assertAlmostEqual(float(gap.mean()),float((stats[1]-stats[2]).sum()/stats[0].sum()),places=5)
    np.testing.assert_array_equal(code[0],np.arange(84))


if __name__=='__main__':
  unittest.main()
