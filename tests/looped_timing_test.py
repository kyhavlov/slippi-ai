"""19/4 timing: every POST and committed input, exact labels and live delay."""
import dataclasses
import unittest
from flax import nnx
import jax
import numpy as np
from slippi_ai import eval_lib, offline_returns
from slippi_ai.jax import saving,policy_learner,jax_utils
from slippi_ai.jax.experimental import looped, future, movement, keygap, keygap_history
from tests.combined_prediction_test import recipe, sample
from tests.looped_test import close


def setup():
  cfg = recipe(.25,.30)
  cfg.network = dict(name='looped', embed=dict(name='simple'),
                     looped=dict(context=21,width=64,inner=96))
  cfg.policy.delay=19
  cfg.policy.frame_skip=4
  cfg.max_names=0
  cfg.embed.controller.type='custom_v1'
  p=saving.policy_from_config_dict(dataclasses.asdict(cfg))
  f=sample(p)
  f=f._replace(state_action=jax.tree.map(lambda x:x[:107],f.state_action),
               is_resetting=f.is_resetting[:107], action_valid=f.action_valid[:107],
               reward=f.reward[:106],outcome_window=np.array([[106,106],[0,0]]),
               offline_returns=offline_returns.Labels(np.ones((21,2),np.float32)))
  f.state_action.state.p0.x[:]=np.arange(107)[:,None]
  f.state_action.action.buttons[:]=np.arange(107)[:,None]%16
  return cfg,p,f


class TimingTest(unittest.TestCase):
  def test_anchors_history_and_labels(self):
    cfg,p,f=setup()
    obs,xy,_,_=looped.belief_labels(f,21,4,19)
    np.testing.assert_array_equal(obs,np.arange(3,84,4))
    np.testing.assert_allclose(np.asarray(xy[:,:, :,0,0])*60,
        np.broadcast_to(np.asarray(obs)[:,None,None]+np.array([6,12,19]),(21,2,3)),atol=1e-5)
    valid=f.action_valid[23:]
    rows=future.indices(f.state_action.state,valid,19,4)
    np.testing.assert_array_equal(rows.anchor,obs+19)
    np.testing.assert_array_equal(rows.end[0],[40,58,76])
    np.testing.assert_array_equal(rows.end[1],[44,62,80])
    _,delta,_,_=movement.fixed_targets(f.state_action.state,valid,19,4)
    np.testing.assert_allclose(delta[0,0,:,0],[18.,36.,54.])
    x=np.arange(107)[None,:]
    h=keygap_history.contexts(x,23)
    np.testing.assert_array_equal(h[0,:,0],np.arange(5,89))
    np.testing.assert_array_equal(h[0,:,-1],np.arange(22,106))
    b=jax.tree.map(jax_utils.swap_axes,f)
    scores=keygap.history_nll_four(keygap_history.History(nnx.Rngs(1)),b.state_action.action)
    self.assertEqual(scores.shape,(2,84))
    learner=policy_learner.PolicyLearner(p,cfg.learner)
    m,_=learner.step(keygap.HistoryBatch(b,scores,(1500,3000)),learner.initial_state(2,nnx.Rngs(1)))
    self.assertEqual(m['policy']['loss'].shape,(2,84))
    for name in ('belief','latent','movement','outcome'):
      self.assertTrue(np.all(np.isfinite(m['policy'][name]['loss'])))

  def test_first_input_and_cache(self):
    _,p,f=setup()
    sa=f.state_action
    @nnx.jit
    def parallel(net,f):
      return net.training_outputs(f,84,None)[:2]
    @nnx.jit
    def step(net,inputs,reset,carry):
      return net.step_with_reset(inputs,reset,carry)
    y,last=parallel(p.network,f)
    carry=p.initial_state(2)
    for i in range(21):
      obs=3+4*i
      window=np.arange(obs-5,obs+1)
      game=jax.tree.map(lambda x:x[np.maximum(0,window)],sa.state)
      valid=np.broadcast_to(window[:,None]>=0,(6,2))
      actions=jax.tree.map(lambda a:a[obs+1:obs+20],sa.action)
      inputs=sa._replace(state=(game,valid), action=actions, name=sa.name[i])
      x,carry=step(p.network,inputs,np.full(2,i==0),carry)
      close(x,y[i])
    close(last,carry)
    sa.state.p0.x[4:]=-333.
    sa.action.buttons[23:]=6
    close(parallel(p.network,f)[0][0],y[0])
    sa.action.buttons[22]=2
    self.assertGreater(np.max(abs(np.asarray(parallel(p.network,f)[0][0]-y[0]))),1e-5)

  def test_every_committed_command_and_reset(self):
    cfg,p,f=setup()
    actor=eval_lib.JaxDelayedAgent(dict(config=dataclasses.asdict(cfg)),2,policy=p,batch_steps=0)
    g=f.state_action.state
    actor.warmup()
    self.assertEqual(actor.delay,19)
    pending=[]
    actual=[]
    for i in range(45):
      reset=np.array([i==0,i==0 or i==9])
      actor.push_filtered(jax.tree.map(lambda x:x[i],g),reset)
      if i==0:pending=list(actor._agent._pending_actions)
      actual.append(actor.pop().controller_state)
      if i==12:
        np.testing.assert_array_equal(actor._agent._window.seen[:,1],[0,0,1,1,1,1])
        np.testing.assert_array_equal(actor.hidden_state.valid.sum(1),[4,1])
    for a in actual[:19]:
      close(a,actor.dummy_sample_outputs.controller_state,0.)
    for j in range(3):
      close(jax.tree.map(lambda x:x[0],actual[20+j]),jax.tree.map(lambda x:x[0],pending[j].controller_state),0.)
    neutral=jax.tree.map(lambda x:np.zeros((4,2),x.dtype),f.state_action.action)
    history=looped.History(neutral)
    for i in range(10):
      block=jax.tree.map(lambda x:x[4*i:4*i+4],f.state_action.action)
      history.append(jax.tree.map(lambda x:x[i],g),np.array([False,False]))
      _,cmd=history.take(p.network,block,np.array([False,i==8]))
      if i>=4:
        np.testing.assert_array_equal(cmd.buttons[:,0],f.state_action.action.buttons[i*4-15:4*i+4,0])
      if i==8:
        np.testing.assert_array_equal(cmd.buttons[:-4,1],0)
