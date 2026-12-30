"""Numerical and integration checks for the opt-in HAL objectives."""

import dataclasses
from hashlib import blake2b
import itertools
from pathlib import Path
import pickle
import sqlite3
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np
import pyarrow as pa
import zstandard

from slippi_ai import data, eval_lib, offline_returns, types, utils
from slippi_ai.corpus_data import CorpusSource, WindowReader
from slippi_ai.jax.experimental import return_conditioning
from slippi_ai.jax import (
  jax_utils,
  learner,
  offline_rl,
  policy_learner,
  saving,
  train_lib,
  train_policy,
)
from slippi_ai.jax.scripts.calibrate_returns import calibrate
from slippi_db import arrow_frames, corpus, offline_return_index, repack_corpus
from tests.frameskip_test import frameskip_config
from tests.imitation_jax_test import make_policy


DAMAGE = 1 / 120
WIN = 50 / 120
HALFLIFE = 8
DISCOUNT = 0.5 ** (1 / (60 * HALFLIFE))
WEIGHTS = offline_returns.RewardWeights(DAMAGE, 1.0, WIN)
REWARD = WEIGHTS._asdict()


def config_for(*, awr=False, condition=False):
  config = frameskip_config()
  config.policy.offline_rl = offline_returns.Config(awr, condition, 1.0 if condition else None)
  component = config.controller_head['autoregressive']['component']
  component['name'] = 'tx_like'
  component['tx_like'].update(hidden_size=8, ffw_multiplier=1)
  return config


def make_arrow_fixture(directory):
  shard = directory / 'games.arrow'
  database = directory / 'corpus.sqlite'
  n = arrow_frames.BLOCK_FRAMES + 200
  game = types._zeros_for_type(types.Game, n)
  game.stage[:] = 32
  game.p0.stocks_left[:] = 1
  game.p2.stocks_left[:] = 2
  game.p0.percent[28:] = 13
  game.p2.percent[6:] = 8
  game.p2.percent[23:] = 12
  game.p2.percent[24:] = 18
  game.p2.percent[65:] = 21
  game.p2.percent[66:] = 32
  game.p2.percent[83:] = 41
  game.p2.percent[84:] = 51
  game.p2.percent[1030:] = 0
  game.p2.stocks_left[1030:] = 1
  game.p2.stocks_left[1190:] = 0
  game.p0.percent[1192:] = 40  # postgame changes excluded
  game.p0.character[:] = 1
  game.p2.character[:] = 18
  inputs = np.full(n, 0b0101, dtype=np.uint8)
  record = arrow_frames.frame_batch(types.array_from_nt(game), np.arange(n) - 123, inputs)
  codec = zstandard.ZstdCompressor()
  schema = arrow_frames.block_schema(b'test')
  columns = repack_corpus._encode(record, None, {}, codec, blake2b())
  with pa.ipc.new_file(shard, schema) as writer:
    for _ in range(12):
      writer.write_batch(pa.record_batch(columns, schema=schema))
  players = corpus.encode(
    [dict(port=0, character=1, name='a'), dict(port=2, character=18, name='b')]
  )
  with sqlite3.connect(database) as db:
    db.executescript(corpus.SCHEMA + corpus.IDENTITY_SCHEMA + corpus.DEDUP_SCHEMA + corpus.INDEXES)
    db.execute(f'PRAGMA user_version={corpus.SCHEMA_VERSION}')
    db.execute('INSERT INTO sources VALUES (1, ?, ?, ?)', ('generated', str(shard), '{}'))
    db.executemany(
      'INSERT INTO categories VALUES (?, ?, ?, ?)',
      ((name, *fields) for name, fields in corpus.CATEGORIES.items()),
    )
    for i in range(1, 13):
      db.execute(
        'INSERT INTO recordings VALUES (?, ?, 1, ?, ?, 32, ?, -123, ?, ?, ?, ?, ?)',
        (
          i,
          f'fixture-{i}',
          'generated',
          'singles',
          n,
          str(shard),
          i - 1,
          players,
          'a.zip',
          'a.slp',
        ),
      )
      db.execute("INSERT INTO events VALUES (?, ?, 'game', 0, 0)", (i, i))
      evidence = corpus.encode(dict(winner_team=0, stockout=i != 3))
      db.execute(
        """INSERT INTO labels(event_id, category, source_id, start, stop, anchor, ports, evidence)
                    VALUES (?, 'synthetic_singles', 1, 0, ?, 0, '[0,2]', ?)""",
        (i, n if i != 1 else 108, evidence),
      )
  return database, shard


class OfflineRewardsTest(unittest.TestCase):
  def test_horizon_and_discount_include_next_frame_through_sixtieth(self):
    gamma = DISCOUNT
    r = np.zeros(67, np.float32)
    r[[5, 6, 65, 66]] = [1000, 8, 3, 11]
    prefixes = np.array([5, 6, 7, 66])
    near = offline_returns.near_returns(r, prefixes, False, gamma)
    np.testing.assert_allclose(near[:2], [8 + 3 * gamma**59, 3 * gamma**58 + 11 * gamma**59])
    self.assertTrue(np.isnan(near[2:]).all())
    tail = offline_returns.near_returns(r, prefixes, True, gamma)
    np.testing.assert_allclose(tail[2:], [3 * gamma**57 + 11 * gamma**58, 0])
    self.assertAlmostEqual(
      float(offline_returns.full_returns(r, gamma)[6]), 8 + 3 * gamma**59 + 11 * gamma**60, places=5
    )

  def test_doubles_elimination_and_share_counter(self):
    own = np.array([[0, 5, 5, 5, 5, 80]])
    opp = np.array([[20, 0, 0, 0, 0, 5], [0, 12, 12, 12, 12, 20]])
    # Opponent loses one stock, shares one (total stays at two), then loses two.
    team_stocks = np.array([[1, 0, 1, 0, 0, 0], [2, 2, 1, 1, 0, 0]])
    events = offline_returns.reward_events(
      [own, opp], [np.full((1, 6), 3), team_stocks], terminal_row=4
    )
    np.testing.assert_allclose(WEIGHTS.apply(events), [0, 1 + 7 * DAMAGE, 0, 1, 1 + WIN, 0])

  def test_doubles_stock_share_with_an_absent_recipient_post(self):
    percents = [np.zeros((2, 6), np.float32)] * 2
    teams = [np.array([[3, 3, 3, 2, 1, 1], [1, 0, 0, 1, 1, 1]]), np.ones((2, 6), int)]
    observed = [
      np.array([[True] * 6, [True, True, False, True, True, True]]),
      np.ones((2, 6), bool),
    ]
    events = offline_returns.reward_events(percents, teams, observed)
    np.testing.assert_array_equal(WEIGHTS.apply(events), [0, -1, 0, 0, -1, 0])
    # A slice beginning with the eliminated player absent needs that zero.
    clipped = [s[:, 2:] for s in teams]
    posts = [o[:, 2:] for o in observed]
    self.assertTrue(offline_returns._unseen_share(clipped, posts))

  def test_human_missing_post_rows_do_not_generate_rewards(self):
    own = np.zeros((1, 5), np.float32)
    opp = np.array([[12.0, 0.0, 12.0, 18.0, 18.0]])
    stocks = [np.ones((1, 5), int), np.array([[1, 0, 1, 1, 0]])]
    observed = [own == 0.0, np.array([[True, False, True, True, False]])]
    events = offline_returns.reward_events([own, opp], stocks, observed, terminal_row=4)
    np.testing.assert_allclose(WEIGHTS.apply(events), [0, 0, 0, 6 * DAMAGE, 1 + WIN])

  def test_index_reader_and_calibration_use_action_start_and_source_tail(self):
    directory = Path(self.enterContext(tempfile.TemporaryDirectory()))
    db, _ = make_arrow_fixture(directory)
    index_path = directory / 'offline.sqlite'
    self.assertEqual(offline_return_index.build(db, index_path, workers=2), 12)
    config = config_for(awr=True, condition=True)
    run = dict(
      policy=dataclasses.asdict(config.policy),
      name_whitelist=[],
      dataset=dict(
        catalog=str(db),
        allowed_characters=['fox'],
        swap=False,
        seed=7,
        test_ratio=0.3,
        singles_blacklist=None,
        doubles_whitelist=None,
      ),
      data=dict(unroll_length=84, batch_size=2, num_workers=1),
      sampling=dict(windows_per_character=10, shares=dict(synthetic_singles=100)),
      learner=dict(reward_halflife=HALFLIFE, reward=REWARD),
    )
    sample = ('fox', 'synthetic_singles', 1, 1, 1, 0, 0, 60)

    def read(run, sample, condition=None):
      reader = WindowReader(db, run, {}, config.observation, run['learner']['reward'])
      return reader.read(sample, False, keep_condition=condition).frames

    direct = read(run, sample)
    gamma = DISCOUNT

    # For an observation at row 5, reward events at 23 and 84 are out
    # of bounds. The first and last counted rows are 24 and 83.
    def near_damage(g):
      return 6 - 13 * g**4 + 3 * g**41 + 11 * g**42 + 9 * g**59

    def full_damage(g):
      return (
        8 + 4 * g**17 + 6 * g**18 - 13 * g**22 + 3 * g**59 + 11 * g**60 + 9 * g**77 + 10 * g**78
      )

    np.testing.assert_allclose(
      direct.offline_returns.near[0], DAMAGE * near_damage(gamma), rtol=1e-6
    )
    np.testing.assert_allclose(
      direct.offline_returns.full[0],
      DAMAGE * full_damage(gamma) + gamma**1024 + (1 + WIN) * gamma**1184,
      rtol=2e-6,
    )
    np.testing.assert_array_equal(direct.value_targets[5:60:6], direct.offline_returns.full[:10])
    run['dataset']['offline_return_index'] = str(index_path)
    keep = np.arange(14) != 3
    indexed = read(run, sample, keep)
    np.testing.assert_array_equal(direct.offline_returns.full, indexed.offline_returns.full)
    np.testing.assert_array_equal(direct.offline_returns.near, indexed.offline_returns.near)
    np.testing.assert_array_equal(indexed.offline_returns.present, keep)
    # A change to weights or discount must affect the same indexed recording and
    # all three learning signals. Re-use the existing compressed event data.
    changed = dict(
      run,
      learner=dict(
        reward_halflife=3, reward=dict(damage_ratio=0.1, stock_scale=2.0, win_reward=0.75)
      ),
    )
    changed_frames = read(changed, sample)
    g = 0.5 ** (1 / (60 * 3))
    near = 0.1 * near_damage(g)
    full = 0.1 * full_damage(g) + 2 * g**1024 + 2.75 * g**1184
    np.testing.assert_allclose(changed_frames.offline_returns.near[0], near, rtol=1e-6)
    np.testing.assert_allclose(changed_frames.offline_returns.full[0], full, rtol=1e-6)
    self.assertEqual(changed_frames.value_targets[5], changed_frames.offline_returns.full[0])
    late = ('fox', 'synthetic_singles', 2, 2, 2, 0, 1186, 14)
    combined = read(run, late)
    unknown = read(run, ('fox', 'synthetic_singles', 3, 3, 3, 0, 1140, 55))
    self.assertTrue(np.isnan(unknown.offline_returns.full).all())
    self.assertTrue(np.isnan(unknown.offline_returns.near[-1]))
    run['policy']['offline_rl']['awr'] = False
    rc_only = read(run, late)
    np.testing.assert_array_equal(combined.offline_returns.near, rc_only.offline_returns.near)
    np.testing.assert_array_equal(rc_only.offline_returns.near, 0)
    self.assertEqual(rc_only.offline_returns.full, ())
    calibration = calibrate(run, count=128)
    self.assertEqual(calibration['overall']['windows'], 128)
    self.assertGreater(calibration['overall']['positive'], 0)
    self.assertEqual(calibration['action_delay_frames'], 18)
    self.assertEqual(calibration['horizon_frames'], 60)
    self.assertEqual(calibration['overall'], calibration['by_mode']['singles'])
    self.assertGreaterEqual(
      calibration['overall']['positive_percentiles']['p99'],
      calibration['overall']['finite_percentiles']['p99'],
    )
    self.assertEqual(calibration, calibrate(run, count=128))

  def test_return_dropout_resumes_without_changing_draws(self):
    source = CorpusSource.__new__(CorpusSource)
    source.plan = SimpleNamespace(
      seed=17, windows=lambda epoch, offset: range(offset, 8300), unroll=84, frame_skip=6
    )
    source.draws = 8300
    source.name_dropout = 0.0
    source.synthetic_name_codes = {}
    source.return_dropout = False
    baseline = list(itertools.islice(source._requests(2), source.draws))
    source.return_dropout = True
    masked = list(itertools.islice(source._requests(2), source.draws))
    self.assertEqual([r[:-1] for r, _ in masked], [r for r, _ in baseline])
    keep = np.stack([r[-1] for r, _ in masked])
    self.assertAlmostEqual(keep.mean(), 0.8, places=2)
    for row, (req, _) in enumerate(itertools.islice(source._requests(2, 8180), 100), 8180):
      np.testing.assert_array_equal(req[-1], keep[row])


class OfflineJaxTest(unittest.TestCase):
  def test_cap_normalization_and_detachment(self):
    advantage = jnp.array([2500.0, 0.0, -15000.0, 17.0, jnp.nan]) / 120.0
    eligible = jnp.array([True, True, True, False, False])
    inactive, _ = offline_rl.advantage_weights(advantage, eligible, False)
    weights, capped = offline_rl.advantage_weights(advantage, eligible, True)
    np.testing.assert_array_equal(inactive, 1)
    np.testing.assert_allclose(weights, [30 / 11, 3 / 11, 0, 1, 1], atol=1e-7)
    np.testing.assert_array_equal(capped, [True, False, False, False, False])
    derivative = jax.grad(lambda a: offline_rl.advantage_weights(a, eligible, True)[0][0])(
      advantage
    )
    np.testing.assert_array_equal(derivative, 0)
    extreme = jnp.full(32, -1e8)
    np.testing.assert_array_equal(offline_rl.advantage_weights(extreme, extreme < 0, True)[0], 1)
    value_head = offline_rl.ValueHead(4, nnx.Rngs(1))
    hidden = jnp.ones((2, 4))
    np.testing.assert_array_equal(jax.grad(lambda x: value_head(x).sum())(hidden), 0)

  def test_decoder_initial_identity_and_conditioned_teacher_forcing(self):
    baseline = make_policy(config_for())
    policy = make_policy(config_for(condition=True))
    head = policy.controller_head
    shape = (2, policy.network.output_size)
    inputs = jnp.ones(shape)
    previous = [head.dummy_controller((2,))] * 6
    present = (jnp.array([0.0, 1.0]), jnp.array([True, True]))
    absent = (jnp.array([jnp.nan, jnp.nan]), jnp.array([False, False]))
    plain = baseline.controller_head.sample(nnx.Rngs(11), inputs, previous)
    zero_init = head.sample(nnx.Rngs(11), inputs, previous, condition=present)
    jax.tree.map(np.testing.assert_array_equal, plain, zero_init)

    # A learned nonzero modulation follows the same path in training and serving.
    decoder = head.return_conditioner
    decoder.projections[0][0].bias[...] = jnp.linspace(-0.2, 0.2, 32)
    decoder.projections[0][0].kernel[...] = jnp.full((128, 32), 0.02)
    samples = head.sample(nnx.Rngs(11), inputs, previous, condition=present)
    unconditioned = head.sample(nnx.Rngs(11), inputs, previous, condition=absent)
    self.assertTrue(
      any(
        np.any(a != b)
        for a, b in zip(jax.tree.leaves(samples), jax.tree.leaves(unconditioned), strict=True)
      )
    )
    jax.tree.map(np.testing.assert_array_equal, plain, unconditioned)
    scores = head.distance_outputs(
      inputs, previous, [x.controller_state for x in samples], condition=present
    )
    for a, b in zip(samples, scores, strict=True):
      jax.tree.map(lambda x, y: np.testing.assert_allclose(x, y, atol=1e-6), a.logits, b.logits)

  def test_arrow_values_reach_awr_objective_and_conditioned_decoder(self):
    directory = Path(self.enterContext(tempfile.TemporaryDirectory()))
    db, _ = make_arrow_fixture(directory)
    index = directory / 'offline.sqlite'
    offline_return_index.build(db, index, workers=1)
    config = config_for(awr=True, condition=True)
    run = dict(
      policy=dataclasses.asdict(config.policy),
      dataset=dict(swap=False, offline_return_index=str(index)),
      data=dict(unroll_length=18),
      learner=dict(reward_halflife=HALFLIFE, reward=REWARD),
    )
    reader = WindowReader(db, run, {}, config.observation, REWARD)
    keep = np.array([[True, False, True], [True, True, True], [True, True, True]])
    requests = [(1, 0, 0, 7), (2, 2, 0, 18), (3, 0, 1139, 18)]
    raw = utils.batch_nest_nt(
      [
        reader.read(
          ('fox', 'synthetic_singles', rid, rid, rid, port, start, length),
          False,
          keep_condition=mask,
        )
        for (rid, port, start, length), mask in zip(requests, keep, strict=True)
      ]
    )

    policy = make_policy(config)

    class OneBatch:
      batch_size = 3

      def __next__(self):
        return raw, 0.0

    manager = train_policy.TrainManager(
      SimpleNamespace(policy=policy, initial_state=policy.initial_state), OneBatch()
    )
    _, _, frames = manager.fetch_batch()

    # Compute the labels from the fixture's event rows, independently of the reader.
    gamma = DISCOUNT
    events = {
      6: 8 * DAMAGE,
      23: 4 * DAMAGE,
      24: 6 * DAMAGE,
      28: -13 * DAMAGE,
      65: 3 * DAMAGE,
      66: 11 * DAMAGE,
      83: 9 * DAMAGE,
      84: 10 * DAMAGE,
      1030: 1,
      1190: 1 + WIN,
    }
    prefixes = (5, 11, 17)
    full = [sum(r * gamma ** (i - t - 1) for i, r in events.items() if i > t) for t in prefixes]
    near = [
      sum(r * gamma ** (i - first) for i, r in events.items() if first <= i < first + 60)
      for first in (24, 30, 36)
    ]
    expected_full = np.array([full, -np.asarray(full), [np.nan] * 3])
    expected_near = np.array(
      [near, -np.asarray(near), [gamma**27 - 27 * DAMAGE * gamma**29, np.nan, np.nan]]
    )
    present = keep & np.isfinite(expected_near)
    np.testing.assert_allclose(frames.offline_returns.full, expected_full, rtol=1e-6)
    np.testing.assert_allclose(frames.offline_returns.near, expected_near, atol=1e-6)
    np.testing.assert_array_equal(frames.offline_returns.present, present)

    # Use known head weights so the expected critic and decoder inputs are numeric.
    policy.awr_head.down.kernel[...] = jnp.zeros_like(policy.awr_head.down.kernel[...])
    policy.awr_head.down.bias[...] = jnp.array([-380.0], jnp.float32)
    conditioner = policy.controller_head.return_conditioner
    conditioner.embed.kernel[...] = jnp.zeros_like(conditioner.embed.kernel[...]).at[0, 0].set(1.0)
    projection = conditioner.projections[0][0]
    width = projection.out_features // 4
    projection.kernel[...] = projection.kernel[...].at[0, width].set(1.0)
    projection.bias[...] = projection.bias[...].at[width].set(0.125)

    shifts = []
    condition = return_conditioning.ReturnConditioner.__call__

    def trace(module, value, mask):
      modulation = condition(module, value, mask)
      shifts.append(np.asarray(modulation[0][0][1][..., 0]))
      return modulation

    score = policy_learner.policy_loss_fn(config.learner)
    saved = dict(config=dataclasses.asdict(config), state=dict(policy=policy.get_state()))
    with patch.object(return_conditioning.ReturnConditioner, '__call__', trace):
      loss, metrics, _ = score(policy, frames, manager.hidden_state, True)
      actor = eval_lib.build_delayed_agent(
        state=saved, batch_size=3, console_delay=0, compile=False
      )
      actor.step(jax.tree.map(lambda x: x[:, 5], raw.frames.state_action.state), np.ones(3, bool))

    safe = np.where(present, expected_near, 0.0)
    expected_shift = np.where(present, 0.125 + safe / (1 + np.exp(-safe)), 0.0)
    self.assertEqual(len(shifts), 2)
    np.testing.assert_allclose(shifts[0], expected_shift.T, atol=1e-7)
    np.testing.assert_allclose(shifts[1], 0.125 + 1 / (1 + np.exp(-1)), atol=1e-7)

    valid = np.arange(18)[None, :] < np.array([7, 18, 18])[:, None]
    without_return = frames._replace(
      offline_returns=frames.offline_returns._replace(present=np.zeros_like(present))
    )
    _, absent, _ = score(policy, without_return, manager.hidden_state, True)
    conditioned_actions = valid & np.repeat(present, 6, axis=1)
    difference = np.asarray(metrics['loss'] - absent['loss'])
    self.assertTrue(np.any(np.abs(difference[conditioned_actions]) > 1e-5))
    np.testing.assert_array_equal(difference[~conditioned_actions], 0.0)
    eligible = valid.reshape(3, 3, 6).any(axis=-1) & np.isfinite(expected_full)
    advantage = np.where(eligible, expected_full + 380.0 / 120.0, 0.0)
    capped = np.minimum(np.exp(advantage[eligible] / 1.25), 10.0)
    weights = np.ones((3, 3))
    weights[eligible] = capped / capped.mean()
    value_loss = (advantage / 1.25) ** 2
    awr = metrics['awr']
    np.testing.assert_array_equal(metrics['action_valid'], valid)
    np.testing.assert_array_equal(awr['eligible'], eligible)
    np.testing.assert_array_equal(awr['capped'], eligible & (advantage >= 1.25 * np.log(10)))
    np.testing.assert_allclose(awr['advantage'], advantage, rtol=1e-6)
    np.testing.assert_allclose(awr['weight'], weights, rtol=1e-6)
    np.testing.assert_allclose(awr['value_loss'], value_loss, rtol=1e-6)
    expected_loss = (metrics['loss'] * np.repeat(weights, 6, axis=1)).sum() / valid.sum()
    expected_loss += value_loss.sum() / eligible.sum()
    np.testing.assert_allclose(loss.mean(), expected_loss, rtol=1e-6)

  def test_unconditioned_policy_only_keeps_awr_warmup(self):
    base = config_for(awr=True)
    config = train_lib.Config(
      policy=base.policy, embed=base.embed, network=base.network,
      controller_head=base.controller_head, max_names=0,
    )
    config.value_function.enabled = False
    config.learner.use_shard_map = False
    config.learner.bf16 = True
    config.learner.batched_lstm_gradients = True
    policy = make_policy(config)
    with patch.object(train_policy, '_train') as train:
      train_lib.train(config)
    trainer = train.call_args.kwargs['make_learner'](
      policy=policy, config=config.learner, mesh=None)
    self.assertNotIn('value_function', jax_utils.get_module_state(trainer))
    self.assertFalse(hasattr(trainer, 'value_optimizer'))
    shape = (2, 108)
    raw = types._zeros_for_type(types.Game, shape)
    frames = data.Frames(
      policy.encode_state_action(data.StateAction(raw, raw.p0.controller, np.zeros(shape, np.int32))),
      np.broadcast_to(np.arange(108) == 0, shape),
      np.zeros((2, 107), np.float32),
      action_valid=np.ones(shape, bool),
      offline_returns=offline_returns.Labels(
        np.broadcast_to(np.array([[-1.], [1.]], np.float32), (2, 14)), (), ()),
    )
    states = trainer.initial_state(2, nnx.Rngs(9))
    trainer.policy_optimizer.step[...] = jnp.array(
      offline_rl.AWR_WARMUP - 1, trainer.policy_optimizer.step.dtype)
    warm, states = trainer.step(frames, states)
    self.assertEqual(set(warm), {'policy'})
    np.testing.assert_array_equal(warm['policy']['awr']['weight'], 1.)
    weighted, states = trainer.step(frames, states)
    weights = np.asarray(weighted['policy']['awr']['weight'])
    self.assertTrue(weighted['policy']['awr']['active'].all())
    self.assertGreater(weights[1].mean(), weights[0].mean())
    np.testing.assert_allclose(weights.mean(), 1., atol=1e-6)
    evaluated, _ = trainer.step(frames, states, train=False)
    np.testing.assert_array_equal(evaluated['policy']['awr']['weight'], 1.)
    self.assertFalse(evaluated['policy']['awr']['active'].any())

  def test_combined_bf16_update_boundary_and_checkpoint_serving(self):
    config = config_for(awr=True, condition=True)
    train_config = train_lib.Config(
      policy=config.policy,
      embed=config.embed,
      network=config.network,
      controller_head=config.controller_head,
      max_names=config.max_names,
    )
    train_config.value_function.separate_network_config = False
    train_config.learner.use_shard_map = False
    train_config.learner.bf16 = True
    policy = make_policy(train_config)
    value = train_lib.value_function_from_config(train_config, nnx.Rngs(3))
    trainer = learner.Learner(policy, value, train_config.learner)
    shape = (2, 36)
    raw = types._zeros_for_type(types.Game, shape)
    encoded = policy.encode_state_action(
      data.StateAction(raw, raw.p0.controller, np.zeros(shape, np.int32))
    )
    mask = np.zeros(shape, bool)
    mask[0, 24:] = True
    mask[1, 24:31] = True
    labels = offline_returns.Labels(
      np.array([[140.0, 20.0], [np.nan, 300.0]], dtype=np.float32),
      np.array([[10.0, 50.0], [-50.0, np.nan]], dtype=np.float32),
      np.array([[True, False], [True, False]]),
    )
    frames = data.Frames(
      encoded,
      np.broadcast_to(np.arange(36) == 0, shape),
      np.zeros((2, 35), np.float32),
      action_valid=mask,
      offline_returns=labels,
    )
    states = trainer.initial_state(2, nnx.Rngs(9))
    trainer.policy_optimizer.step[...] = jnp.array(4095, trainer.policy_optimizer.step.dtype)
    warm, states = trainer.step(frames, states)
    np.testing.assert_array_equal(warm['policy']['awr']['weight'], 1)
    self.assertFalse(warm['policy']['awr']['active'].any())
    saved = pickle.loads(
      pickle.dumps(
        dict(config=dataclasses.asdict(train_config), state=jax_utils.get_module_state(trainer))
      )
    )
    fresh = learner.Learner(
      make_policy(train_config),
      train_lib.value_function_from_config(train_config, nnx.Rngs(3)),
      train_config.learner,
    )
    jax_utils.set_module_state(fresh, saved['state'])
    weighted, states = fresh.step(frames, states)
    self.assertTrue(weighted['policy']['awr']['active'].all())
    self.assertTrue(np.isfinite(weighted['policy']['loss']).all())
    eligible = np.asarray(weighted['policy']['awr']['eligible'], bool)
    self.assertEqual(eligible.sum(), 3)
    np.testing.assert_allclose(weighted['policy']['awr']['weight'][eligible].mean(), 1.0)
    eval_stats, _ = fresh.step(frames, states, train=False)
    np.testing.assert_array_equal(eval_stats['policy']['awr']['weight'], 1)
    self.assertFalse(eval_stats['policy']['awr']['active'].any())
    for target in (None, 1.0, 'absent'):
      actor = eval_lib.build_delayed_agent(
        state=saved, batch_size=2, console_delay=0, compile=False, return_target=target
      )
      self.assertEqual(actor.policy.frame_skip, 6)
      game = jax.tree.map(lambda x: x[:, 0], raw)
      results = [actor.step(game, np.full(2, i == 0)) for i in range(25)]
      self.assertTrue(np.isfinite(results[-1].controller_state.main_stick.x).all())
    restored = saving.load_policy_from_state(saved)
    self.assertEqual(restored.offline_rl.inference_return, 1.0)
