"""Opt-in six-frame observation encoder and shared-depth policy for 18/6 or 19/4 IL.

K/V contain only observations. Commands are injected after the final read.
Time-major at the policy boundary, batch-major in attention and cache.
"""
import math
from typing import NamedTuple

from flax import nnx
import jax
import jax.numpy as jnp
import optax

from slippi_ai.action_space import custom_v1
from slippi_ai.jax import jax_utils, networks, offline_rl
from slippi_ai.jax.experimental import future

SKIP = 6
DELAY = 18
HEADS = 8
DIM = 64
COMPONENTS = 4
FIELDS = (4, 4, 512, 7, 2)
EMA_RATE = -math.expm1(-math.log(2.) / 1999.)


def linear(a, b, rngs):
  return nnx.Linear(a, b, use_bias=False, rngs=rngs)


class Norm(nnx.Module):
  """Accumulate in fp32, including when the model uses bf16."""
  def __init__(self, width):
    self.scale = nnx.Param(jnp.ones(width))

  def __call__(self, x):
    y = x.astype(jnp.float32)
    y = y * jax.lax.rsqrt(jnp.mean(jnp.square(y), -1, keepdims=True) + 1e-6)
    return (y * self.scale[...]).astype(x.dtype)


class SwiGLU(nnx.Module):
  def __init__(self, width, inner, rngs):
    self.up = linear(width, inner * 2, rngs)
    self.down = linear(inner, width, rngs)

  def __call__(self, z):
    a, b = jnp.split(self.up(z), 2, axis=-1)
    if z.dtype == jnp.float16:
      # Keep residuals in float32. Scale the projection input by an exact
      # power of two before multiplying in half precision.
      product = (jax.nn.silu(a).astype(jnp.float32) * b) / 256
      return 256 * jnp.matmul(product.astype(z.dtype), self.down.kernel[...],
                              preferred_element_type=jnp.float32)
    return self.down(jax.nn.silu(a) * b)


class Refine(nnx.Module):
  def __init__(self, width, inner, rngs, passes=4):
    if passes not in (4, 8):
      raise ValueError('Looped refinement requires four or eight trained passes')
    self.context = nnx.Linear(width, width, rngs=rngs)
    self.offsets = nnx.Param(.02 * jax.random.normal(rngs.params(), (passes, width)))
    self.norm = Norm(width)
    self.gate = nnx.Linear(width, width, bias_init=nnx.initializers.constant(-2.), rngs=rngs)
    self.shared = SwiGLU(width, inner, rngs)
    self.final = Norm(width)

  def __call__(self, c):
    # With trained weights both the context projection and the accumulated
    # refinement residual can exceed the finite range of float16. Only
    # narrow the normalized inputs to the next projection.
    z = c
    if c.dtype == jnp.float16:
      h = jnp.matmul(c, self.context.kernel[...], preferred_element_type=jnp.float32)
      h = h + self.context.bias[...]
    else:
      h = self.context(c)
    for offset in self.offsets[...]:
      u = self.norm(z + h + offset).astype(c.dtype)
      # Keep the gate separate. XLA otherwise merges it with the wide up
      # projection and materializes their concatenated gradient at each pass.
      gate_input = jax.lax.optimization_barrier(u) if u.dtype == jnp.bfloat16 else u
      z = z + jax.nn.sigmoid(self.gate(gate_input)) * self.shared(u)
    return self.final(z).astype(c.dtype)


def rotate(x, positions):
  angle = positions[:, None] * 1000. ** (-jnp.arange(0, DIM, 2) / DIM)
  c, s = [f(angle).astype(x.dtype)[:, None, :] for f in (jnp.cos, jnp.sin)]
  a, b = jnp.split(x, 2, axis=-1)
  return jnp.concatenate((a * c - b * s, b * c + a * s), -1)


class Read(nnx.Module):
  def __init__(self, hidden, rngs):
    self.norm = Norm(hidden)
    self.query = linear(hidden, HEADS * DIM, rngs)
    self.output = linear(HEADS * DIM, hidden, rngs)
    self.ff_norm = Norm(hidden)
    self.ff = SwiGLU(hidden, 3 * hidden // 2, rngs)

  def __call__(self, x, k, v, mask, positions):
    q = self.query(self.norm(x).astype(k.dtype)).reshape(*x.shape[:2], HEADS, DIM)
    q = rotate(q, positions)
    if q.dtype == jnp.float16:
      # The JAX attention primitive requires F16_F16_F32, unsupported by
      # XLA on some inference GPUs. Keep the same fp32 logits and softmax.
      scores = jnp.einsum('bthd,bshd->bhts', q, k, preferred_element_type=jnp.float32)
      scores = jnp.where(mask[:, None], scores / math.sqrt(DIM), jnp.finfo(scores.dtype).min)
      prob = jax.nn.softmax(scores, -1).astype(v.dtype)
      y = jnp.einsum('bhts,bshd->bthd', prob, v)
    else:
      y = jax.nn.dot_product_attention(q, k, v, mask=mask[:, None])
    # An all-masked query can otherwise read uniform weights on some backends.
    y = jnp.where(mask.any(-1)[..., None, None], y, 0.)
    x = x + self.output(y.reshape(*x.shape[:2], -1))
    return x + self.ff(self.ff_norm(x).astype(k.dtype))


class Cache(NamedTuple):
  kv: jax.Array
  valid: jax.Array


class Memory(nnx.Module):
  def __init__(self, width, context, rngs):
    if context < 2:
      raise ValueError('Need at least two observations in the attention window')
    self.context = context
    h = width // 2
    self.project = linear(width, 2 * HEADS * DIM, rngs)
    self.kv_norm = Norm(DIM)
    self.input = linear(width, h, rngs)
    self.reads = nnx.List([Read(h, rngs) for _ in range(2)])
    self.out_norm = Norm(h)
    self.output = linear(h, width, rngs)

  def empty(self, batch, dtype):
    shape = (batch,) if isinstance(batch, int) else tuple(batch)
    return Cache(jnp.zeros((*shape, self.context - 1, 2, HEADS, DIM), dtype),
                 jnp.zeros((*shape, self.context - 1), bool))

  def __call__(self, x, valid, resets, cache=None):
    b, n = x.shape[:2]
    kv = self.kv_norm(self.project(x).reshape(b, n, 2, HEADS, DIM))
    segment = resets.astype(jnp.int32).cumsum(1)
    query_segment = segment
    if cache is not None:
      kv = jnp.concatenate((cache.kv, kv), 1)
      valid = jnp.concatenate((cache.valid, valid), 1)
      segment = jnp.pad(segment, ((0, 0), (cache.valid.shape[1], 0)))
    span = kv.shape[1]
    pos = jnp.arange(span)
    age = pos[-n:, None] - pos[None, :]
    mask = ((age >= 0) & (age < self.context) & valid[:, None, :] &
            (segment[:, None, :] == query_segment[..., None]))
    k, v = rotate(kv[:, :, 0], pos), kv[:, :, 1]
    h = self.input(x)
    for layer in self.reads:
      h = layer(h, k, v, mask, pos[-n:])
    # Shift unrotated keys so long games never accumulate rotary error.
    keep = valid & (segment == segment[:, -1:])
    cut = self.context - 1
    pad = max(0, cut - span)
    keys = jnp.where(keep[..., None, None, None], kv, 0.)[:, -cut:]
    tail = Cache(jnp.pad(keys, ((0, 0), (pad, 0), (0, 0), (0, 0), (0, 0))),
                 jnp.pad(keep[:, -cut:], ((0, 0), (pad, 0))))
    return x + self.output(self.out_norm(h).astype(x.dtype)), tail


class Temporal(nnx.Module):
  """Six frames become two valid-convolution outputs plus the latest frame."""
  def __init__(self, size, channels, rngs):
    self.project = nnx.Linear(size, channels, rngs=rngs)
    self.first = nnx.Conv(channels, channels, (3,), padding='VALID', rngs=rngs)
    self.second = nnx.Conv(channels, channels * 2, (3,), padding='VALID', rngs=rngs)
    self.out = nnx.Linear(3 * channels, size, rngs=rngs)

  def __call__(self, x, mask):
    y = jnp.where(mask[..., None], jax.nn.silu(self.project(x)), 0.)
    z = jax.nn.silu(self.second(jax.nn.silu(self.first(y))))
    recent = jnp.concatenate((z.mean(-2), y[..., -1, :]), -1)
    return jnp.where(mask[..., -1, None], self.out(recent), 0.)


class Belief(nnx.Module):
  def __init__(self, width, rngs):
    self.horizon = nnx.Param(.02 * jax.random.normal(rngs.params(), (3, 32)))
    self.hidden = nnx.Linear(width + 96 + 35, width, rngs=rngs)
    self.out = nnx.Linear(width, 64, rngs=rngs)
    self.mix = nnx.Linear(64, COMPONENTS, rngs=rngs)
    self.query = linear(41, 64, rngs)
    self.readout = nnx.Linear(64, COMPONENTS * sum(FIELDS), rngs=rngs)

  def __call__(self, h, commands, supervise):
    count = 3 if supervise else 1
    shape = (*h.shape[:-1], count)
    mask = jnp.tri(3, dtype=h.dtype)[-count:]
    prefix = commands[..., None, :, :] * mask[..., None]
    z = jnp.concatenate((
        jnp.broadcast_to(h[..., None, :], (*shape, h.shape[-1])),
        prefix.reshape(*shape, 96), jnp.broadcast_to(mask, (*shape, 3)),
        jnp.broadcast_to(self.horizon[-count:], (*shape, 32))), -1)
    return jax.nn.silu(self.out(jax.nn.silu(self.hidden(z))))

  def logits(self, y, query):
    # Shared opponent query. A component describes all players at ONE horizon.
    z = y[..., None, :] + self.query(query.astype(y.dtype))[:, :, None]
    return self.mix(y), self.readout(jax.nn.silu(z)).reshape(*z.shape[:-1], COMPONENTS, -1)


def field_nll(mix, raw, xy, labels, mask):
  """Joint likelihood including absolute XY and the final one-frame difference."""
  mu, scale, *categories = jnp.split(raw.astype(jnp.float32), (4, 8, 520, 527), -1)
  sigma = jnp.clip(jax.nn.softplus(scale), .05, 3.)
  truth = jnp.where(mask[..., None], xy, 0.)[..., None, :]
  logp = (-.5 * jnp.square((truth - mu) / sigma) - jnp.log(sigma)
          - .5 * math.log(2 * math.pi)).sum(-1)
  fields = 4 * mask.astype(jnp.int32)
  for logits, label in zip(categories, labels, strict=True):
    ok = mask & (label >= 0) & (label < logits.shape[-1])
    ids = jnp.broadcast_to(jnp.where(ok, label, 0)[..., None], logits.shape[:-1])
    ce = optax.softmax_cross_entropy_with_integer_labels(logits, ids.astype(jnp.int32))
    logp -= jnp.where(ok[..., None], ce, 0.)
    fields += ok
  joint = jnp.where(mask[..., None], logp, 0.).sum(-2)
  nll = -jax.nn.logsumexp(jax.nn.log_softmax(mix.astype(jnp.float32)) + joint, -1)
  return nll / jnp.maximum(fields.sum(-1), 1)


def belief_labels(frames, count, skip=SKIP, delay=DELAY):
  game = frames.state_action.state
  obs = skip - 1 + jnp.arange(count) * skip
  target = obs[:, None] + jnp.array([6, 12, delay])
  def take(x):
    return x[target].swapaxes(1, 2)
  pos = jnp.stack([future.stack(game, k) for k in ('x', 'y')], -1).astype(jnp.float32)
  velocity = pos - jnp.roll(pos, 1, axis=0)
  xy = take(jnp.concatenate((pos / jnp.array([60., 40.]), velocity / 3.), -1))
  labels = (take(future.stack(game, 'action')), take(future.stack(game, 'jumps_left')),
            take(~future.stack(game, 'on_ground')))
  known = jnp.stack([(p.status.port != 0) & p.timing.available & ~p.is_dead
                     & (p.stocks_left > 0) for p in game[:4]], -1)
  stock = future.stack(game, 'stocks_left')
  change = stock != jnp.roll(stock, 1, axis=0)
  stop = jnp.cumsum((~known) | change | frames.is_resetting[..., None], axis=0)
  valid = known[obs, :, None] & (take(stop) == stop[obs, :, None])
  if not isinstance(frames.outcome_window, tuple):
    valid &= (target[:, None, :, None] <= frames.outcome_window[0][None, :, None, None])
  return obs, xy, labels, valid


def belief_objective(net, y, frames, batch_axis):
  obs, xy, labels, mask = belief_labels(frames, len(y), net.skip, net.delay)
  query = future.player_queries(frames.state_action.state, obs)
  mix, raw = net.belief.logits(y, query)
  error = field_nll(mix, raw, xy, labels, mask)
  use = mask.any(-1) & frames.action_valid[net.delay + net.skip:].reshape(len(y), net.skip, -1).any(1)[..., None]
  total = offline_rl.sum_batch(use, batch_axis)
  norm = offline_rl.sum_batch(jnp.ones_like(use[0, :, 0]), batch_axis)
  per_batch = jnp.where(use, error, 0.).sum((0, 2)) * norm / jnp.maximum(total, 1)
  stats = dict(loss=offline_rl.sum_batch(per_batch, batch_axis) / norm, targets=total)
  metrics = jax.tree.map(lambda x: jnp.broadcast_to(x, (1, y.shape[1])), stats)
  metrics['objective'] = .1 * per_batch[None]
  return metrics


class Network(networks.StateActionNetwork):
  """The IL path runs all decisions in parallel. The live path carries K/V."""
  looped = True
  teammate_name_conditioning = False
  pair_memory = None

  def __init__(self, module, pooling, rngs, width, inner, context, prefix_frames=0, skip=SKIP, passes=4):
    if skip not in (4, 6) or (skip == 4 and prefix_frames):
      raise ValueError('Supported schedules are 18/6 or 19/4 without attention warmup')
    self.skip = skip
    self.delay = 19 if skip == 4 else DELAY
    if not 0 <= prefix_frames < context * SKIP or prefix_frames % SKIP:
      raise ValueError('Attention prefix must be complete blocks shorter than the cache span')
    self.prefix_frames = prefix_frames
    self._embed_module = module
    self.pooling = pooling
    self.interactions = None  # Installed by saving.policy_from_configs.
    self.width = width
    game = module._embed_game
    self.fighter_size = game.embedding[0][1].size
    self.fighters = Temporal(self.fighter_size, 64, rngs)
    self.scene = Temporal(game.size - 4 * self.fighter_size, 64, rngs)
    self.obs = nnx.Linear(pooling.output_size, width, rngs=rngs)
    self.norm = Norm(width)
    self.memory = Memory(width, context, rngs)
    nb, ns = custom_v1.Config.default().create_bucketer().axis_sizes
    self.buttons = nnx.Embed(nb, 32, rngs=rngs)
    self.sticks = nnx.Embed(ns, 32, rngs=rngs)
    self.commands = nnx.Linear(((self.delay + 2) // 3) * 64, 32, rngs=rngs)
    self.belief = Belief(width, rngs)
    self.merge = nnx.Linear(width + 160, width, rngs=rngs)
    self.refine = Refine(width, inner, rngs, passes)

  @property
  def output_size(self):
    return self.width

  def initial_state(self, batch_size, rngs):
    return self.memory.empty(batch_size, jax_utils.module_dtype(self))

  def dummy(self, shape):
    return self._embed_module.dummy(shape)

  def encode_game(self, game):
    return self._embed_module.encode_game(game)

  def encode(self, state_action):
    return self._embed_module.encode(state_action)

  def observations(self, game, available):
    # [decisions, frames, batch] -> [decisions, batch, (players), frames, channels].
    x = self._embed_module.embed_game(game).astype(self.obs.kernel[...].dtype)
    d, _, b = x.shape[:3]
    k = 4 * self.fighter_size
    mask = available.swapaxes(1, 2)
    present = jnp.stack([p.status.port != 0 for p in game[:4]], -1)
    players = x[..., :k].reshape(d, 6, b, 4, -1).transpose(0, 2, 3, 1, 4)
    temporal = self.fighters(players, mask[:, :, None] & present.transpose(0, 2, 3, 1))
    scene = self.scene(x[..., k:].swapaxes(1, 2), mask)
    latest = jax.tree.map(lambda z: z[:, -1], game)
    combined = x[:, -1] + jnp.concatenate((temporal.reshape(d, b, k), scene), -1)
    encoded = self.pooling(self.interactions(combined, latest))
    return self.norm(self.obs(encoded))

  def forward(self, game, available, controls, reset, cache=None, *, supervise=False):
    x = self.observations(game, available)
    h, cache = self.memory(x.swapaxes(0, 1), available[:, -1].T, reset.T, cache)
    # Only observation memory crosses decisions. The teacher can
    # advance through the tail without decoding its unexecuted commands.
    h = h[:, :controls.buttons.shape[0]].swapaxes(0, 1)
    action = jnp.concatenate((self.buttons(controls.buttons),
                              self.sticks(controls.main_stick)), -1)
    # nnx.Embed returns fp32 even with a low-precision weight table.
    if h.dtype in (jnp.bfloat16, jnp.float16):
      action = action.astype(h.dtype)
    if self.delay == 19:
      # Shared projection, with groups covering +1..6, +7..12 and +13..19.
      # Pad with structural zeros only after embedding so no command is repeated.
      zero = jnp.zeros_like(action[..., :1, :])
      action = jnp.concatenate((action[..., :6, :], zero, action[..., 6:12, :],
                                zero, action[..., 12:, :]), -2)
    cmd = jax.nn.silu(self.commands(action.reshape(*h.shape[:2], 3, -1)))
    y = self.belief(h, cmd, supervise)
    c = self.merge(jnp.concatenate((h, cmd.reshape(*h.shape[:2], 96), y[..., -1, :]), -1))
    return self.refine(c), cache, y

  def rollout_features(self, states, context, decisions, cache, *, advance_all=False):
    """Replay exactly the actor's POST windows and committed controls."""
    count = len(context.available) if advance_all else decisions
    indices = jnp.arange(count)[:, None] * self.skip + jnp.arange(SKIP)

    def windows(prefix, x):
      return jnp.concatenate((prefix, x), axis=0)[indices]

    game = jax.tree.map(windows, context.prefix, states)
    valid = context.available[:count].swapaxes(1, 2)
    commands = jax.tree.map(lambda x: x[:decisions], context.previous_actions)
    h, cache, _ = self.forward(
        game, valid, commands, context.is_resetting[:count], cache)
    return h, cache

  def prefix_cache(self, history):
    """Build only observation K/V. History never enters the command or label arrays."""
    game, available = history
    n, b = available.shape
    if n != self.prefix_frames:
      raise ValueError('Mismatched attention prefix')
    def group(x):
      return x.reshape(n // SKIP, SKIP, b, *x.shape[2:])
    seen = group(available)
    x = self.observations(jax.tree.map(group, game), seen).swapaxes(0, 1)
    kv = self.memory.project(x).reshape(b, n // SKIP, 2, HEADS, DIM)
    return Cache(self.memory.kv_norm(kv), seen[:, -1].T)

  def training_outputs(self, frames, unroll, batch_axis):
    skip, delay = self.skip, self.delay
    if unroll != self.memory.context * skip:
      raise ValueError('The attention context must match the IL window')
    sa = frames.state_action
    count = unroll // skip
    # Each plan sees the last six POSTs. At 19/4 the windows overlap by two.
    # Never borrow the two missing POSTs at the beginning from the future.
    start = jnp.arange(count)[:, None] * skip
    posts = start + skip - 6 + jnp.arange(6)
    def group(x):
      if skip == 6:
        return x[:unroll].reshape(count, 6, *x.shape[1:])
      return x[jnp.maximum(posts, 0)]
    rows = start + skip + jnp.arange(delay)
    controls = jax.tree.map(lambda x: x[rows].swapaxes(1, 2), sa.action)
    reset = group(frames.is_resetting)
    valid = jnp.cumsum(reset, 1) == reset.sum(1, keepdims=True)
    valid &= posts[..., None] >= 0
    if not isinstance(frames.outcome_window, tuple):
      valid &= posts[..., None] <= frames.outcome_window[0]
    resets = reset[:, -skip:].any(1)
    cache = None
    if self.prefix_frames:
      if not frames.attention_history:
        raise ValueError('Missing attention prefix')
      cache = self.prefix_cache(frames.attention_history)
      # Row 0 marks an independent training sample. Its own history is safe.
      # Honor an actual game start and any resets within the observation block.
      resets = resets.at[0].set((resets[0] & ~cache.valid[:, -1]) | reset[0, 1:].any(0))
    outputs, state, y = self.forward(jax.tree.map(group, sa.state), valid, controls,
                                      resets, cache=cache, supervise=True)
    return outputs, state, belief_objective(self, y, frames, batch_axis)

  def step(self, inputs, prev_state):
    reset = jnp.zeros(inputs.name.shape, bool)
    return self.step_with_reset(inputs, reset, prev_state)

  def step_with_reset(self, inputs, reset, prev_state):
    game, valid = inputs.state
    controls = jax.tree.map(lambda x: x.T[None], inputs.action)
    h, cache, _ = self.forward(jax.tree.map(lambda x: x[None], game), valid[None],
                               controls, reset[None], prev_state)
    return h[0], cache


def actor_ema(policy):
  # Copy parameters once, independently of Adam and the .99 latent teacher.
  return nnx.map(lambda _, v: nnx.Variable(v[...].copy()), policy)


def update_ema(ema, policy):
  state = nnx.state(ema)
  current = nnx.state(policy).to_pure_dict()
  updated = jax.tree.map(lambda a, b: a + EMA_RATE * (b - a),
                        state.to_pure_dict(), current)
  nnx.replace_by_pure_dict(state, updated)
  nnx.update(ema, state)


def ema_checkpoint(checkpoint):
  """Evaluation-only view. Raw policy and resume state remain untouched."""
  return dict(checkpoint, state=dict(policy=checkpoint['state']['actor_ema']))


class History:
  """BasicAgent's per-frame buffer. A new lane starts with masked observations."""

  def __init__(self, neutral):
    import numpy as np
    self.seen = np.zeros((SKIP, neutral.buttons.shape[1]), bool)
    self.games = None
    self.neutral = neutral
    skip = neutral.buttons.shape[0]
    self.delay = 19 if skip == 4 else DELAY
    self.previous = (neutral,) * ((self.delay - 1) // skip)

  def append(self, game, reset):
    import numpy as np
    if game is None:
      raise ValueError('Looped policy needs all six filtered observations')
    if self.games is None:
      self.games = jax.tree.map(lambda x: np.zeros((SKIP, *x.shape), x.dtype), game)
    self.seen[:, reset] = False
    self.seen[:-1] = self.seen[1:]
    self.seen[-1] = True
    def shift(buf, x):
      buf[:-1] = buf[1:]
      buf[-1] = x
    jax.tree.map(shift, self.games, game)

  def take(self, network, latest, reset, *, observed=None):
    if reset.any():
      self.previous = tuple(networks.where_pytree(reset[None, :], self.neutral, x)
                            for x in self.previous)
    # A 19-frame queue spans five four-input blocks. Retain the last 19
    # controls, dropping only the oldest one already visible at the boundary.
    commands = jax.tree.map(lambda *xs: jnp.concatenate(xs, 0)[-self.delay:], *self.previous, latest)
    self.commands = commands
    self.previous = (*self.previous[1:], latest)
    games, valid = (self.games, self.seen.copy()) if observed is None else observed
    return (network.encode_game(games), valid), commands
