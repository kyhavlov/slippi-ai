"""Synchronized evaluation transport, filtering, delay and looped history parity."""
import dataclasses
import multiprocessing as mp
import unittest
from types import SimpleNamespace
from unittest import mock

import jax
import numpy as np
from melee.enums import Action

from slippi_ai import eval_lib, observations, types, utils
from slippi_ai.jax import saving
from slippi_ai.sim_env import fixed_evaluation
from slippi_ai.sim_env.inference_pages import FixedPanel, ObservationPages, HISTORY
from tests.combined_prediction_test import recipe


def game(n, t):
  g = utils.map_nt(lambda tp: np.zeros(n, tp), types.reify_tuple_type(types.Game))
  g.stage[:] = 31
  for i, p in enumerate(g[:4]):
    p.stocks_left[:] = 4
    p.status.port[:] = i+1
    p.timing.available[:] = True
    p.x[:] = np.arange(n) + 10*i + t
    p.character[:] = [1, 7, 2, 14][i]
    p.action[:] = (Action.EDGE_ROLL_QUICK.value if t % 11 < 6 else
                   Action.FORWARD_TECH.value if t % 11 < 9 else 14)
    p.timing.animation[:] = t % 11
  return g


def equal(a, b):
  jax.tree.map(np.testing.assert_array_equal, a, b)


class RecordedFrames:
  """Finite input streams with staggered ends. No games or live simulator."""

  def __init__(self, num_envs, *, ticks, **unused):
    self.ticks = np.array(ticks)
    self.t = 0
    self.n = num_envs
    self.game_batch_buffers = SimpleNamespace(game=game(2*self.n, 0))
    self.samples = []
    self.forced = False

  def write_current_game(self, batch, reset):
    np.testing.assert_array_equal(reset, self.t == 0)
    batch.game = game(2*self.n, self.t)

  def advance(self, controls):
    self.samples.append(controls.main_stick.x)
    self.t += 1

  def finish_games(self):
    self.forced = True

  def pop_completed_games(self):
    done = self.ticks > self.t if self.forced else self.ticks == self.t
    return [dict(env_id=int(i), tail_timeout=self.forced, left=np.array(self.samples)[:, i])
            for i in np.flatnonzero(done)]

  def stop(self):
    pass


def replay_worker(*args):
  with mock.patch.object(fixed_evaluation, 'SimBatchedEnvironment', RecordedFrames):
    original_worker(*args)


original_worker = fixed_evaluation._worker


class EvaluationPagesTest(unittest.TestCase):
  def test_tail_limits_across_shards(self):
    owners = np.repeat([[0,1,2,3],[4,5,5,4]], [1100,100], axis=0).T
    owners[:, 550:1100] = owners[::-1, 550:1100]
    groups, counts, limits = fixed_evaluation._matchups(owners,[275]*4+[100],.01)
    self.assertEqual(list(counts.values()), [1100,100])
    self.assertEqual(list(limits.values()), [11,1])
    self.assertEqual(groups[0], groups[3])
    with self.assertRaises(ValueError):
      fixed_evaluation._matchups(owners,[1200],.01)

  def test_tail_at_next_barrier_without_extra_frames(self):
    cfg = recipe(.25, .30)
    cfg.policy.delay, cfg.policy.frame_skip = 18, 6
    cfg.max_names = 0
    cfg.embed.controller.type = 'custom_v1'
    cfg = dataclasses.asdict(cfg)
    policy = saving.policy_from_config_dict(cfg)
    agents = [eval_lib.JaxDelayedAgent(dict(config=cfg), 2*n, policy=policy, seed=11)
              for n in (100,1)]
    rows = [(np.repeat([0,1],100),np.tile(np.arange(100),2)),
            (np.array([0,1]),np.array([100,100]))]
    shards = [dict(ticks=t, num_envs=len(t), max_frame_id=30000, stop_after_game=True)
              for t in ([2]*50, [3]*49+[28000], [10])]
    log = []
    with mock.patch.object(fixed_evaluation, '_worker', replay_worker):
      records = fixed_evaluation.evaluate_fixed(
          agents, rows, shards, ctx=mp.get_context('spawn'), progress=log.append)
    self.assertEqual([i for i,g in enumerate(records) if g['tail_timeout']], [99])
    self.assertEqual(records[99]['last_tick'], 3)
    self.assertEqual(len(records[99]['left']), 4)
    self.assertEqual(records[100]['last_tick'], 9)
    self.assertEqual(log[-1]['tail_timeouts'], 1)
    self.assertEqual(log[1]['actors'], 1)

  def test_staggered_retirement(self):
    cfg = recipe(.25, .30)
    cfg.policy.delay, cfg.policy.frame_skip = 18, 6
    cfg.max_names = 0
    cfg.embed.controller.type = 'custom_v1'
    cfg = dataclasses.asdict(cfg)
    p = saving.policy_from_config_dict(cfg)
    def make(batch):
      return eval_lib.JaxDelayedAgent(dict(config=cfg), batch, policy=p, seed=71)
    # Shard one releases a whole actor. Shard two ends mid-page twice.
    agents = [make(2), make(4)]
    rows = [(np.array([0,1]),np.array([0,0])),
            (np.array([0,0,1,1]),np.array([1,2,1,2]))]
    shards = [dict(ticks=t, num_envs=len(t), max_frame_id=100, stop_after_game=True)
              for t in ([7], [23, 37])]
    log, finished = [], []
    with mock.patch.object(fixed_evaluation, '_worker', replay_worker):
      records = fixed_evaluation.evaluate_fixed(
          agents, rows, shards, ctx=mp.get_context('spawn'),
          on_game=finished.append, progress=log.append)
    self.assertEqual([x['env_id'] for x in records], [0,1,2])
    self.assertEqual([x['last_tick'] for x in records], [6,22,36])
    self.assertCountEqual([x['env_id'] for x in finished], [0,1,2])
    self.assertEqual([x['actors'] for x in log], [2,2]+[1]*8+[0])
    self.assertEqual([x['tick'] for x in log], list(range(0,44,4)))
    ref = make(4)
    for t in range(37):
      output = ref.step(game(4,t), np.full(4,t==0))
      action = ref.embed_controller.decode(jax.device_get(output.controller_state))
      for i in range(2):
        if t <= records[i+1]['last_tick']:
          self.assertEqual(action.main_stick.x[i], records[i+1]['left'][t])

  def test_routing_and_history_with_crossed_workers(self):
    ctx = mp.get_context('spawn')
    n = 7
    indices = np.random.default_rng(17).permutation(n*4)
    rows = [np.divmod(part, n) for part in np.split(indices, [13, 19])]
    config = observations.ObservationConfig()
    for stride in (4,6):
      pages = ObservationPages.allocate(ctx, rows, n, stride)
      windows = [pages.windows(i) for i in range(len(rows))]
      writers = [pages.writer(start, count, config) for start,count in ((0,3),(3,4))]
      ref = observations.ObservationFilter(config)
      expected = []
      for t in range(4*stride+1):
        g = game(4*n, t)
        for j, x in enumerate(jax.tree.leaves(g)):
          if x.dtype.kind == 'f':
            x[:] = 1000*j + 30*t + np.arange(4*n)
        for writer, sl in zip(writers, [slice(3),slice(3,None)]):
          writer.write(jax.tree.map(lambda x: x.reshape(4,n)[:,sl].flatten(), g))
        expected.append(ref.filter(g, t==0))
        if t % stride:
          continue
        for i, (p,l) in enumerate(rows):
          out = windows[i][(t//stride)%2]
          def check(y,*xs):
            target = np.zeros_like(y)
            target[-len(xs):] = np.stack(xs)[:,p*n+l]
            np.testing.assert_array_equal(y,target)
          jax.tree.map(check, out, *expected[-HISTORY:])
      with self.assertRaises(ValueError):
        pages.writer(3, 5, config)
    with self.assertRaises(ValueError):
      ObservationPages.allocate(ctx,[(np.array([0,0]),np.array([0,0]))],2,4)

  def test_interleaved_sides_and_dirty_start(self):
    n = 64
    ports = np.arange(2)[:, None]
    lanes = np.tile(np.arange(n), (2, 1))
    ports = (ports + lanes) % 2
    rows = list(zip(ports, lanes))
    pages = ObservationPages.allocate(mp.get_context('spawn'), rows, n, 4)
    np.frombuffer(pages.storage, dtype=np.uint8).fill(1)
    writers = [pages.writer(i, n//2, observations.ObservationConfig())
               for i in (0, n//2)]
    self.assertTrue(all(len(w.scattered) == 4 for w in writers))
    for t in range(9):
      g = game(n*2, t)
      for i, writer in enumerate(writers):
        writer.write(jax.tree.map(lambda x: x.reshape(2,2,-1)[:, i].flatten(), g))
      if t % 4 == 0:
        for k in range(2):
          actual = pages.windows(k)[t//4%2].p0.x
          offset = np.arange(t-5, t+1)[:, None]
          wanted = np.where(offset >= 0, ports[k]*n + lanes[k] + offset, 0)
          np.testing.assert_array_equal(actual, wanted)

  def test_actions_and_memory(self):
    for loop,skip,delay,stride in [(True,4,19,4),(True,6,18,6),(False,6,18,4)]:
      with self.subTest(looped=loop,skip=skip):
        self._check_agent(loop,skip,delay,stride)

  def _check_agent(self, loop, skip, delay, stride):
    cfg = recipe(.25,.30)
    if loop:
      cfg.network = dict(name='looped', embed=dict(name='simple'),
                         looped=dict(context=5,width=64,inner=96))
    cfg.policy.delay = delay
    cfg.policy.frame_skip = skip
    cfg.max_names = 0
    cfg.embed.controller.type = 'custom_v1'
    cfg = dataclasses.asdict(cfg)
    p = saving.policy_from_config_dict(cfg)
    def make():
      return eval_lib.JaxDelayedAgent(dict(config=cfg),2,policy=p,batch_steps=0,seed=71)
    a,b = make(),make()
    panel = FixedPanel(mp.get_context('spawn'), [b],
        [(np.array([0,1]),np.array([0,0]))], 1, stride)
    reader = panel.windows[0]
    writer = panel.shared.worker(0, 1)
    reset,keep = np.ones(2,bool),np.zeros(2,bool)
    with self.assertRaises(ValueError):
      b.push_observation_page(reader[0],0,stride)
    for t in range(0,8*stride+1,stride):
      queued = panel.pop(t)
      codes, controls = writer.read()
      for j in range(stride):
        mask = reset if (t+j)==0 else keep
        output = a.pop_queued_action(mask)
        equal(output, queued[0][j])
        host = jax.device_get(output.controller_state)
        equal(host, jax.tree.map(lambda x: x[j], codes))
        equal(a.embed_controller.decode(host), jax.tree.map(lambda x: x[j], controls))
      for tick in range(max(0,t-stride+1),t+1):
        g = game(2,tick)
        writer.write(g)
        a.push(g, reset if tick==0 else keep)
      panel.submit(t)
      equal(a.hidden_state,b.hidden_state)
      equal(a._agent._prev_controller,b._agent._prev_controller)
      equal(list(a._agent._pending_actions),list(b._agent._pending_actions))
      equal(a.peek_n(a._output_queue.qsize()),b.peek_n(b._output_queue.qsize()))
