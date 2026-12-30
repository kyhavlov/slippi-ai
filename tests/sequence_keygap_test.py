import dataclasses
import io
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import jax
import jax.numpy as jnp
import numpy as np

from slippi_ai.jax import jax_utils, policy_learner, saving
from slippi_ai.jax.experimental import keygap, keygap_cache, sequence_data
from tests.combined_prediction_test import recipe, sample
from tests.offline_imitation_test import make_arrow_fixture, REWARD
from slippi_ai import corpus_data


class SequenceKeygapTest(unittest.TestCase):

  def test_real_arrow_clip_end_and_original_ticket(self):
    root = Path(self.enterContext(tempfile.TemporaryDirectory()))
    db, _ = make_arrow_fixture(root)
    cfg = recipe(0., 0.)
    run = dict(policy=dataclasses.asdict(cfg.policy), dataset=dict(swap=True, catalog=str(db),
               allowed_characters=['fox'], seed=7, test_ratio=.3, singles_blacklist=None,
               doubles_whitelist=None), learner=dict(reward_halflife=8),
               sampling=dict(windows_per_character=10, shares=dict(synthetic_singles=100)),
               data=dict(unroll_length=84,batch_size=2,num_workers=1))
    args = (db, run, {}, cfg.observation, REWARD)
    seq = sequence_data.Reader(*args)
    for i, expected in [(1,73),(2,84)]:
      request = ('fox','synthetic_singles',i,i,i,0,0,84)
      window = seq.read(request,False)
      self.assertEqual(int(window.frames.action_valid.sum()),84)
      self.assertEqual(int(window.frames.complete.sum()),expected)
      self.assertEqual(window.frames.players.shape,(14,4,21))
      self.assertEqual(window.frames.controls.shape,(119,13))
    readers=[]
    for factory in (corpus_data.WindowReader,sequence_data.Reader):
      loader=corpus_data.CorpusSource(run,{},cfg.observation,REWARD,test=False,reader_class=factory)
      self.addCleanup(loader.close)
      readers.append(loader)
    self.assertEqual(readers[0].schedule_id,readers[1].schedule_id)
    a,b = [next(r)[0] for r in readers]
    self.assertEqual(keygap_cache.ticket(a,b''),keygap_cache.ticket(b,b''))
    np.testing.assert_array_equal(a.frames.action_valid,b.frames.action_valid)

  def test_tail_and_holes(self):
    v = np.ones(95, bool)
    self.assertTrue(sequence_data.sequence_mask(v).all())
    v[-1] = False
    self.assertEqual(sequence_data.sequence_mask(v).sum(), 83)
    v[84:] = False
    self.assertEqual(sequence_data.sequence_mask(v).sum(), 73)
    v[24] = False
    kept = sequence_data.sequence_mask(v)
    np.testing.assert_array_equal(np.flatnonzero(~kept[:73]), np.arange(13,25))

  def test_percentiles_sign_and_mass(self):
    gap = jnp.array([[-2., 1., 3., 50.], [0., 2., 5., 99.]])
    valid = jnp.ones_like(gap, bool).at[1,3].set(False)
    complete = valid.at[0,3].set(False)
    want = np.array([[.75,.75+1.5*.4**5,.75+1.5*.8**5,1.],
                     [.75,.75+1.5*.6**5,2.25,1.]])
    np.testing.assert_allclose(keygap.sequence_factor(gap,complete),want,rtol=1e-6)
    w = jnp.array([[.8,2.,1.,.5]])
    m = dict(awr=dict(weight=w), action_valid=valid)
    base = jnp.broadcast_to(w, valid.shape)
    plain = keygap.weight_actions(base, m, gap, 2)
    neutral = keygap.weight_actions(base, m, gap, 2, sequence=(gap, jnp.zeros_like(complete)))
    np.testing.assert_array_equal(plain, neutral)
    seq = keygap.weight_actions(base, m, gap, 2, sequence=(gap, complete))
    expected = np.array(plain) * want
    expected *= np.sum(np.asarray(base)*np.asarray(valid))/expected.sum()
    np.testing.assert_allclose(seq, expected, rtol=1e-6)
    self.assertAlmostEqual(float(seq.sum()), float(plain.sum()), places=5)

  def test_auxiliary_mean_excludes_invalid_and_empty(self):
    gap = jnp.arange(12.)[None]
    valid = jnp.arange(12)[None] < 4
    weights = keygap.auxiliary_factor(gap, valid)
    np.testing.assert_allclose(weights, [[.6+2.4*np.mean((np.arange(4)/3)**5),1.]], rtol=1e-6)

  def test_auxiliary_does_not_change_control_or_value(self):
    cfg=recipe(.25,.30)
    p=saving.policy_from_config_dict(dataclasses.asdict(cfg))
    frames=jax.tree.map(jax_utils.swap_axes, sample(p))
    gap=jnp.arange(168,dtype=jnp.float32).reshape(2,84)
    scored=keygap.ScoredBatch(frames,gap)
    h=p.initial_state(2)
    def losses(f):
      return policy_learner._policy_loss_fn(p,f,h,True)
    l,m,_=losses(scored)
    unit=losses(scored._replace(auxiliary=jnp.ones((2,14))))
    jax.tree.map(np.testing.assert_array_equal,unit[:2],(l,m))
    weight=keygap.auxiliary_factor(gap,frames.action_valid[:,24:])
    y,n,_=losses(scored._replace(auxiliary=weight))
    for name in ('controller','awr','loss','keygap'):
      jax.tree.map(np.testing.assert_array_equal,m[name],n[name])
    for k in ('movement','latent','outcome'):
      self.assertFalse(np.array_equal(m[k]['objective'],n[k]['objective']))
    delta=sum(n[k]['objective']-m[k]['objective'] for k in ('movement','latent','outcome'))
    np.testing.assert_allclose(y-l,delta[:,0],atol=2.e-6)
    _,o,_=losses(scored._replace(sequence=(gap, jnp.ones_like(gap,bool))))
    for k in ('movement','latent','outcome','awr'):
      jax.tree.map(np.testing.assert_array_equal,m[k],o[k])

  def test_sequence_file_resume_fingerprint_and_alignment(self):
    fp=io.BytesIO()
    info=SimpleNamespace(meta=SimpleNamespace(slp_md5=['x','y']), main_player_index=[2,0],
                         teammate_index=[0,1], opponent_order=([3,2],[1,3]))
    meta=SimpleNamespace(info=info,start=[5,13],end=[113,121])
    batch=SimpleNamespace(meta=meta,frames=SimpleNamespace(action_valid=np.ones((2,108),bool)))
    gap=np.arange(168,dtype=np.float32).reshape(2,84)
    eligible=gap%3!=0
    def cache(step=0,writing=False,fp_id='a'):
      fp.seek(0)
      return keygap_cache.SequenceFile(fp,'schedule',fp_id*64,step,gap.shape,writing)
    w=cache(writing=True)
    w.write(batch,gap*eligible,eligible)
    w.write(batch,-gap*eligible,eligible)
    g,e=cache(1).read(batch)
    np.testing.assert_array_equal(g,-gap*eligible)
    np.testing.assert_array_equal(e,eligible)
    with self.assertRaises(ValueError):
      cache(fp_id='b')
    with self.assertRaises(ValueError):
      cache(2).read(batch)
    meta.start[1]+=1
    with self.assertRaises(ValueError):
      cache().read(batch)


if __name__=='__main__':
  unittest.main()
