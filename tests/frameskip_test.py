import dataclasses
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np
import pyarrow as pa

from slippi_ai import data, eval_lib
from slippi_ai.action_space import custom_v1
from slippi_ai.types import Stick
from slippi_ai.policy_types import DistanceOutputs
from slippi_ai.jax import controller_heads, policies, policy_learner, saving, train_policy
from slippi_db import arrow_frames
from tests.imitation_jax_test import make_policy, tiny_config


def frameskip_config():
  config = tiny_config()
  config.policy = policies.PolicyConfig(delay=18, frame_skip=6)
  config.controller_head['name'] = 'autoregressive'
  config.controller_head['autoregressive']['component']['lstm']['hidden_size'] = 8
  return config


class FrameskipTest(unittest.TestCase):
  def test_imitation_alignment_and_partial_block(self):
    config = frameskip_config()
    config.policy.teammate_name_conditioning = True
    policy = make_policy(config)
    sa = policy.network.dummy((108, 2))
    rows = np.arange(108, dtype=np.int32)[:, None]
    ticks = np.broadcast_to(rows, (108, 2))
    sa = sa._replace(
        state=sa.state._replace(stage=ticks), action=jax.tree.map(lambda _: ticks, sa.action[0]),
        name=ticks, teammate_name=ticks + 1)
    resets = np.zeros(ticks.shape, dtype=bool)
    resets[0] = True
    resets[10, 0] = True
    mask = (ticks >= 24) & (ticks < 107)
    mask[27, 1] = False
    frames = data.Frames(sa, resets, np.zeros((107, 2), np.float32), action_valid=mask)
    initial = policy.initial_state(2)

    def unroll(_, inputs, reset, carry):
      np.testing.assert_array_equal(inputs.state.stage, ticks[5:84:6])
      np.testing.assert_array_equal(inputs.name, ticks[5:84:6])
      np.testing.assert_array_equal(inputs.teammate_name, (ticks + 1)[5:84:6])
      np.testing.assert_array_equal(
          np.stack([x.main_stick.x for x in inputs.action]),
          ticks[18:102].reshape(14, 6, 2).swapaxes(0, 1))
      np.testing.assert_array_equal(np.where(reset), ([0, 0, 1], [0, 1, 0]))
      return jnp.zeros((14, 2, policy.network.output_size)), carry

    def score(_, outputs, previous, target):
      del outputs
      np.testing.assert_array_equal(
          np.stack([x.main_stick.x for x in previous]),
          ticks[18:102].reshape(14, 6, 2).swapaxes(0, 1))
      np.testing.assert_array_equal(
          np.stack([x.main_stick.x for x in target]),
          ticks[24:108].reshape(14, 6, 2).swapaxes(0, 1))
      return [DistanceOutputs(distance=action, logits=()) for action in target]

    with (mock.patch.object(type(policy.network), 'unroll', unroll),
          mock.patch.object(controller_heads.FrameSkipAutoRegressive, 'distance_outputs', score)):
      _, metrics, _ = policy.imitation_loss(frames, initial)
    np.testing.assert_array_equal(metrics['action_valid'], mask[24:])
    np.testing.assert_array_equal(metrics['controller']['main_stick']['x'],
                                  np.where(mask[24:], ticks[24:], 0))

  def test_decoder_carry_connects_actions_within_a_block(self):
    policy = make_policy(frameskip_config())
    head = policy.controller_head
    inputs = jnp.ones((2, policy.network.output_size))
    neutral = head.dummy_controller((2,))
    previous = [neutral] * 6
    samples = head.sample(nnx.Rngs(12), inputs, previous)
    targets = [sample.controller_state for sample in samples]
    scored = head.distance_outputs(inputs, previous, targets)
    for sample, score in zip(samples, scored, strict=True):
      for sampled, teacher_forced in zip(jax.tree.leaves(sample.logits),
                                         jax.tree.leaves(score.logits), strict=True):
        np.testing.assert_allclose(sampled, teacher_forced, atol=1e-6)

    first = targets[0]
    changed = first._replace(main_stick=first.main_stick._replace(
        x=(first.main_stick.x + 1) % 3))
    rescored = head.distance_outputs(inputs, previous, [changed, *targets[1:]])
    self.assertTrue(any(
        np.any(np.abs(before - after) > 1e-6)
        for before, after in zip(jax.tree.leaves(scored[1].logits),
                                 jax.tree.leaves(rescored[1].logits), strict=True)))

  def test_actor_executes_six_actions_on_successive_frames_with_delay(self):
    config = frameskip_config()
    config.policy.teammate_name_conditioning = True
    policy = make_policy(config)
    actor = eval_lib.build_delayed_agent(
        state=dict(config=dataclasses.asdict(config), state=dict(policy=policy.get_state()),
                   name_map={'Cody': 0, 'Ralph': 1}),
        name='', teammate_name=['Cody', 'Ralph'],
        console_delay=0, batch_size=2, compile=False)
    policy = actor.policy
    game = policy.network.dummy((2,)).state
    neutral = actor.dummy_sample_outputs.controller_state.main_stick.x
    np.testing.assert_array_equal(
        policy.controller_head.decode_controller(actor.dummy_sample_outputs.controller_state).main_stick.x,
        np.full(2, 0.5))
    observations = []

    def sample(p, _rngs, inputs, carry, reset, temperature=None):
      del p, temperature
      obs = np.asarray(inputs.state.p0.x).astype(np.int32)
      observations.append((obs.copy(), np.asarray(reset).copy(),
                           np.asarray(inputs.teammate_name).copy()))
      template = policy.controller_head.dummy_sample_outputs((6, 2))
      controller = template.controller_state
      x = obs[None, :] * 10 + np.arange(6)[:, None]
      block = template._replace(controller_state=controller._replace(
          main_stick=controller.main_stick._replace(x=x)))
      return tuple(jax.tree.map(lambda a: a[i], block) for i in range(6)), carry

    outputs = []
    with mock.patch.object(policies.Policy, 'sample', sample):
      for t in range(42):
        obs = game._replace(p0=game.p0._replace(x=np.full(2, t + 1, dtype=np.float32)))
        reset = np.array([t in (0, 20), t == 0])
        if t == 20:
          actor.set_teammate_name_code([1, 1])
        outputs.append(actor.step(obs, reset).controller_state.main_stick.x)

    np.testing.assert_array_equal([x[0][0] for x in observations], [1, 7, 13, 19, 25, 31, 37])
    self.assertTrue(observations[4][1][0])
    np.testing.assert_array_equal(
        [x[2] for x in observations], [[0, 1]] * 4 + [[1, 1]] * 3)
    np.testing.assert_array_equal(np.asarray(outputs)[:18], np.broadcast_to(neutral, (18, 2)))
    expected = np.concatenate([10 * (t + 1) + np.arange(6) for t in range(0, 24, 6)])
    np.testing.assert_array_equal(np.asarray(outputs)[18:, 1], expected)
    np.testing.assert_array_equal(np.asarray(outputs)[20:, 0], np.full(22, neutral[0]))

  def test_early_action_matches_push_then_pop_through_resets(self):
    config = frameskip_config()
    policy = make_policy(config)
    state = dict(config=dataclasses.asdict(config), state=dict(policy=policy.get_state()),
                 name_map={'Cody': 0, 'Ralph': 1})
    regular, early = [
        eval_lib.build_delayed_agent(state=state, name='Cody', console_delay=0,
                                     batch_size=6, compile=True)
        for _ in range(2)]
    game = regular.policy.network.dummy((6,)).state
    for actor in (regular, early):
      actor.mask_reset_logits = False
    for t in range(78):
      reset = (np.arange(6) == t - 24) | (t == 0) | (np.arange(6) == t - 46)
      game = game._replace(p0=game.p0._replace(x=np.arange(6, dtype=np.float32) + t))
      names = np.where(t >= 24 + np.arange(6), 1, 0)
      regular.set_name_code(names)
      regular.push(game, reset)
      expected = regular.pop()
      actual = early.pop_queued_action(reset)
      early.set_name_code(names)
      early.push(game, reset)
      jax.tree.map(np.testing.assert_array_equal, actual, expected)
      if t in (23, 35, 41, 65, 77):
        jax.tree.map(np.testing.assert_array_equal, early.peek_n(18), regular.peek_n(18))
        jax.tree.map(np.testing.assert_array_equal, early.chunk_context, regular.chunk_context)

  def test_full_rematch_discards_pending_outputs_without_device_execution(self):
    # A complete local game can end between any two inputs in a chunk.
    policy = make_policy(frameskip_config())
    actor = policy.build_agent(batch_size=2, name_code=0)
    # Lower-precision agents can return some logits in float32.
    neutral = actor._neutral_output
    actor._neutral_output = neutral._replace(
        logits=jax.tree.map(lambda x: x.astype(jnp.float16), neutral.logits))
    game = policy.network.dummy((2,)).state
    both = np.ones(2, bool)
    neither = np.zeros(2, bool)
    for i in range(3):
      actor.step_device(game, both if i == 0 else neither)

    self.assertEqual(len(actor._pending_actions), 3)
    with jax.no_execution():
      discarded = [actor.step_device(game, both if i == 0 else neither)
                   for i in range(3)]
    for output in discarded:
      jax.tree.map(np.testing.assert_array_equal, output, neutral)
      self.assertEqual(jax.tree.map(lambda x: x.dtype, output),
                       jax.tree.map(lambda x: x.dtype, neutral))
    self.assertFalse(actor._pending_actions)
    actor.step_device(game, neither)
    previous, reset = actor.chunk_context
    np.testing.assert_array_equal(reset, both)
    jax.tree.map(np.testing.assert_array_equal, previous, actor._neutral_block)

  def test_practice_startup_history_at_each_reset_phase(self):
    config = frameskip_config()
    policy = make_policy(config)
    actor = eval_lib.build_delayed_agent(
        state=dict(config=dataclasses.asdict(config), state=dict(policy=policy.get_state()),
                   name_map={'Cody': 0}),
        name='', console_delay=0, batch_size=6, compile=False)
    game = policy.network.dummy((6,)).state
    neutral = actor.dummy_sample_outputs.controller_state
    held = neutral._replace(buttons=neutral.buttons._replace(A=np.ones(6, dtype=bool)))
    # Lane j resets on frame j (1..6). The next decision at 6 predicts
    # actions for 24..29. Its previous block 18..23 has j held inputs.
    phases = np.arange(1, 7)
    for t in range(7):
      reset = phases == t
      actor.push(game, reset, startup=(held, phases <= t))
      actor.pop()
    previous, reset = actor.chunk_context
    np.testing.assert_array_equal(reset, np.ones(6, dtype=bool))
    np.testing.assert_array_equal(previous.buttons.A, np.arange(6)[:, None] < phases)

  def test_arrow_window_pads_partial_action_block(self):
    rows = np.arange(50)
    ports = np.asarray((rows >= 24) * 2, dtype=np.uint8)
    record = arrow_frames.frame_batch(pa.nulls(50, type=arrow_frames.SCHEMA.field(0).type),
                                      rows - 123, ports)
    with tempfile.TemporaryDirectory() as tmp:
      with arrow_frames.write_shard(tmp) as shard:
        loc = shard.add(record)
      path = str(Path(tmp) / loc.shard)
      window = arrow_frames.read_window(path, loc.batch, 50, 1, 0, 25,
                                        unroll=84, delay=18, frame_skip=6)
      self.assertIsNone(arrow_frames.read_window(path, loc.batch, 50, 0, 0, 25,
                                                 unroll=84, delay=18, frame_skip=6))
    self.assertEqual(window.num_rows, 108)
    np.testing.assert_array_equal(window.column('frame_id').to_numpy()[:49], rows[:49] - 123)
    np.testing.assert_array_equal(
        arrow_frames.action_target_mask(window, 1, start=0, length=84, delay=18, frame_skip=6),
        np.arange(84) < 25)

  def test_trajectory_offset_is_sampled_once_per_replay(self):
    policy = make_policy(frameskip_config())
    game = policy.network.dummy((360,)).state
    reader = data.TrajectoryManager(iter(range(3)), unroll_length=108,
                                    overlap=24, random_offset=6)
    reader.action_valid = np.ones(360, bool)
    with (mock.patch.object(reader, 'load_game', return_value=game),
          mock.patch.object(data.random, 'randrange', side_effect=[8, 4]) as phase):
      starts = [reader.grab_chunk().meta.start for _ in range(5)]
    self.assertEqual(starts, [8, 92, 176, 4, 88])
    self.assertEqual([call.args for call in phase.call_args_list], [(253,), (6,)])

  def test_custom_v1_maps_square_gate_corners_to_outer_ring(self):
    bucketer = custom_v1.Config.default().main_stick_config.create_bucketer()
    x = np.array([1, 1, 0, 0], dtype=np.float32)
    y = np.array([1, 0, 1, 0], dtype=np.float32)
    corners = bucketer.bucket(Stick(x, y))
    in_gate = bucketer.bucket(Stick(0.5 + (x - 0.5) * 0.7, 0.5 + (y - 0.5) * 0.7))
    np.testing.assert_array_equal(corners, in_gate)

  def test_action_slot_losses_ignore_padding_across_batches(self):
    first = dict(loss=[[1, 4, 30, 40, 50, 60]], action_valid=[[1, 1, 0, 0, 0, 0]])
    second = dict(loss=[[5, 10, 15, 40, 50, 60], [9, 20, 30, 40, 50, 60]],
                  action_valid=[[1, 1, 1, 0, 0, 0], [1, 0, 0, 0, 0, 0]])
    totals = (train_policy._action_slot_totals(first, 6)
              + train_policy._action_slot_totals(second, 6))
    self.assertEqual(train_policy._action_slot_losses(totals), {'1': 5., '2': 7., '3': 15.})

  def test_policy_update_and_checkpoint(self):
    config = frameskip_config()
    config.learner.bf16 = True
    config.embed.controller.type = 'custom_v1'
    config.network['tx_like'].update(layer_norm='nnx', gelu_approximate=True)
    component = config.controller_head['autoregressive']['component']
    component['name'] = 'tx_like'
    component['tx_like'].update(
        hidden_size=8, layer_norm='nnx', gelu_approximate=True)
    policy = make_policy(config)
    learner = policy_learner.PolicyLearner(policy, config.learner)
    shape = (2, 108)
    sa = policy.network.dummy(shape)
    frames = data.Frames(
        sa._replace(action=sa.action[0]), np.arange(108)[None, :] == np.zeros((2, 1), dtype=np.int32),
        np.zeros((2, 107), dtype=np.float32),
        action_valid=np.broadcast_to(np.arange(108) < 107, shape))
    carry = learner.initial_state(2, nnx.Rngs(0))
    _, metrics, _ = learner.jit_step(frames, carry, train=True)
    self.assertTrue(np.isfinite(metrics['loss']).all())
    self.assertEqual(float(metrics['action_valid'].sum()), 166)
    restored = saving.load_policy_from_state(
        dict(config=dataclasses.asdict(config), state=dict(policy=policy.get_state())))
    self.assertEqual((restored.delay, restored.frame_skip), (18, 6))
    actor = restored.build_agent(batch_size=2, name_code=0, pack_args=True)
    actor.warmup()
    game = restored.network.dummy((2,)).state
    actor.step(game, np.ones(2, bool))
    self.assertEqual(len(actor._pending_actions), 5)
    actor.step(game, np.zeros(2, bool))
    self.assertEqual(len(actor._pending_actions), 4)


if __name__ == '__main__':
  unittest.main()
