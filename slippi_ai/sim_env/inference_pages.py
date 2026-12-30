"""Double-buffered observations for synchronized, one-game-per-lane evaluations.

Workers write directly to the final policy rows. Page zero starts with one
visible observation. On each subsequent handoff, the producer owns the other
page and borrows only the read-only suffix of the current page. No lane is
recycled. Actors must submit the current page before releasing the next one.
"""
import dataclasses
import math

import jax
import numpy as np

from slippi_ai import observations, types, utils
from slippi_ai.action_space.custom_v1 import ControllerV1
from slippi_ai.jax.experimental.looped import SKIP as HISTORY


@dataclasses.dataclass(frozen=True)
class ObservationPages:
  storage: object
  starts: tuple[int, ...]
  # For each physical port and lane, the actor index and row in its batch.
  actor: np.ndarray
  row: np.ndarray
  stride: int

  @classmethod
  def allocate(cls, ctx, rows, num_games, stride):
    """rows[i] is the pair of physical port and lane arrays for actor i."""
    if not 0 < stride <= HISTORY or not rows or num_games <= 0:
      raise ValueError('Invalid observation page dimensions')
    total = sum(len(p) for p, _ in rows)
    if total % num_games:
      raise ValueError('Each game must have the same number of players')
    actor = np.full((total // num_games, num_games), -1, np.int32)
    row = np.empty_like(actor)
    starts = [0]
    for i, (ports, lanes) in enumerate(rows):
      ports, lanes = np.asarray(ports), np.asarray(lanes)
      if (ports.ndim != 1 or ports.shape != lanes.shape or not len(ports)
          or np.any(ports < 0) or np.any(lanes < 0)
          or np.any(ports >= len(actor)) or np.any(lanes >= num_games)):
        raise ValueError('Invalid port or game index')
      actor[ports, lanes] = i
      row[ports, lanes] = np.arange(len(ports))
      starts.append(starts[-1] + len(ports))
    if (actor < 0).any():
      raise ValueError('Expected exactly one owner for every player')
    layout = cls(None, tuple(starts), actor, row, stride)
    _, nbytes = layout._arrays()
    return dataclasses.replace(layout, storage=ctx.RawArray('b', nbytes))

  def _arrays(self):
    offset = 0
    def field(dtype):
      nonlocal offset
      offset = (offset + 63) // 64 * 64
      shape = (2, self.starts[-1] * HISTORY)
      start = offset
      offset += math.prod(shape) * np.dtype(dtype).itemsize
      if self.storage is not None:
        return np.ndarray(shape, dtype, buffer=self.storage, offset=start)
    return utils.map_nt(field, types.reify_tuple_type(types.Game)), offset

  def windows(self, actor):
    """Two zero-copy time-major Game views for a fixed actor."""
    a, b = self.starts[actor:actor + 2]
    arrays, _ = self._arrays()
    return tuple(jax.tree.map(
        lambda x: x[p, a*HISTORY:b*HISTORY].reshape(HISTORY, b-a), arrays)
                 for p in range(2))

  def writer(self, start, count, config, *, require_timing=False, require_status=False):
    return ObservationWriter(self, start, count, observations.ObservationFilter(
        config, require_timing=require_timing, require_status=require_status))


class ObservationWriter:
  """One producer owns a disjoint range of games in port-major order."""

  def __init__(self, pages, start, count, obs_filter):
    if count < 1 or start < 0 or start + count > pages.actor.shape[1]:
      raise ValueError('Invalid worker range')
    self.stride = pages.stride
    self.filter = obs_filter
    self.tick = 0
    lanes = slice(start, start + count)
    actor = pages.actor[:, lanes].reshape(-1)
    row = pages.row[:, lanes].reshape(-1)
    # A side-swapped panel typically has one contiguous run per port. For
    # shuffled assignments, index each actor once per port instead of creating
    # hundreds of per-field views for every individual seat.
    self.runs = []
    self.scattered = []
    views = {}
    for base in range(0, len(actor), count):
      owners = actor[base:base+count]
      for k in np.unique(owners):
        if k not in views:
          views[k] = tuple(jax.tree.leaves(w) for w in pages.windows(k))
        src = base + np.flatnonzero(owners == k)
        dest = row[src]
        if np.all(np.diff(src) == 1) and np.all(np.diff(dest) == 1):
          dst = slice(dest[0], dest[-1]+1)
          target = tuple([x[:, dst] for x in page] for page in views[k])
          self.runs.append((slice(src[0], src[-1]+1), target))
        else:
          self.scattered.append((src, dest, views[k]))

  def write_window(self, game, used):
    """Publish [port, time, lane] columns into one actor page."""
    if (self.tick - 1) % self.stride or not 0 < used <= self.stride:
      raise ValueError('Expected a page-aligned evaluation window')
    page = ((self.tick - 1) // self.stride + 1) % 2
    overlap = HISTORY - self.stride
    rows = slice(overlap, overlap + used)
    def time_major(x):
      return x[:, :used].transpose(1, 0, 2).reshape(used, -1)
    current = jax.tree.leaves(self.filter.filter_time(utils.map_nt(time_major, game)))
    for src, targets in self.runs:
      for dst, prev, x in zip(targets[page], targets[1-page], current, strict=True):
        if overlap:
          dst[:overlap] = prev[-overlap:]
        dst[rows] = x[:, src]
    for src, dest, targets in self.scattered:
      for dst, prev, x in zip(targets[page], targets[1-page], current, strict=True):
        if overlap:
          dst[:overlap, dest] = prev[-overlap:, dest]
        dst[rows, dest] = x[:, src]
    self.tick += used

  def write(self, game):
    """Copy one borrowed simulator observation, including startup masking."""
    t = self.tick
    self.tick += 1
    page = ((t + self.stride - 1) // self.stride) % 2
    overlap = HISTORY - self.stride
    pos = overlap + (t-1) % self.stride
    current = jax.tree.leaves(self.filter.filter(game, t == 0))
    for src, targets in self.runs:
      if not t:
        for dst in targets[page]:
          dst[:pos] = 0
      elif pos == overlap and overlap:
        for dst, prev in zip(targets[page], targets[1-page], strict=True):
          dst[:overlap] = prev[-overlap:]
      for dst, x in zip(targets[page], current, strict=True):
        dst[pos] = x[src]
    for src, dest, targets in self.scattered:
      if not t:
        for dst in targets[page]:
          dst[:pos, dest] = 0
      elif pos == overlap and overlap:
        for dst, prev in zip(targets[page], targets[1-page], strict=True):
          dst[:overlap, dest] = prev[-overlap:, dest]
      for dst, x in zip(targets[page], current, strict=True):
        dst[pos, dest] = x[src]


@dataclasses.dataclass(frozen=True)
class PanelBuffers:
  """Only the shared pages and small CPU tables go to simulation workers."""
  pages: ObservationPages
  codes: object
  table: types.Controller
  config: observations.ObservationConfig
  require_timing: bool
  require_status: bool

  def commands(self):
    return np.frombuffer(self.codes, np.uint16).reshape(
        2, self.pages.stride, self.pages.starts[-1])

  def worker(self, start, count):
    return PanelWorker(self, start, count)


class PanelWorker:
  """CPU end of a fixed batch. All player arrays use port-major order."""

  def __init__(self, shared, start, count):
    writer = shared.pages.writer(
        start, count, shared.config, require_timing=shared.require_timing,
        require_status=shared.require_status)
    self.write = writer.write
    self.write_window = writer.write_window
    self.commands = shared.commands()
    self.table = shared.table
    # Static inverse routing. Gather only the two small action codes per row.
    p = shared.pages
    lanes = slice(start, start + count)
    self.indices = (np.asarray(p.starts)[p.actor[:, lanes]] +
                    p.row[:, lanes]).ravel()

  def read(self):
    """Return action codes and decoded inputs [stride, ports * count]."""
    b, s = np.take(self.commands, self.indices, axis=-1)
    codes = ControllerV1(b, s)
    return codes, decode_commands(self.table, codes)


def decode_commands(table, codes):
  fields = utils.map_nt(lambda x: x[codes.buttons], table._replace(main_stick=()))
  main = types.Stick(*(x[codes.main_stick] for x in table.main_stick))
  return fields._replace(main_stick=main)


def decoder_table(embedding):
  # custom_v1 puts every field except main stick into a single button code.
  # Derive both independent tables from the actor's actual decoder, including
  # stick rounding. Never instantiate a second controller configuration here.
  sizes = embedding.map(lambda leaf: leaf.size)
  if not isinstance(sizes, ControllerV1):
    raise ValueError('Batched command decoding requires custom_v1 controllers')
  b, s = (np.arange(n, dtype=np.uint16) for n in sizes)
  fields = embedding.decode(ControllerV1(b, np.zeros_like(b)))
  main = embedding.decode(ControllerV1(np.zeros_like(s), s)).main_stick
  return fields._replace(main_stick=main)


class FixedPanel:
  """Synchronous delayed actors, one uninterrupted game per lane.

  Construct on the inference device. Pass only .shared to worker processes.
  Workers write the first POST at tick 0 and signal ready. At each barrier
  call pop(tick), release workers, then submit(tick) while workers advance
  stride frames and write the opposite page. Retire only whole actors.
  """

  def __init__(self, ctx, agents, rows, num_games, stride):
    self.agents = tuple(agents)
    if not self.agents:
      raise ValueError('Missing actors')
    self.stride = stride
    pages = ObservationPages.allocate(ctx, rows, num_games, stride)
    self.windows = []
    self.keep = []
    self.config = self.agents[0].observation_filter.config
    table = decoder_table(self.agents[0].embed_controller)
    for i, (ag, (p, _)) in enumerate(zip(self.agents, rows, strict=True)):
      if (len(ag.name_code) != len(p) or ag.delay < 2*stride - 1 or
          ag.policy.frame_skip <= 1 or ag.observation_filter.config != self.config or
          (getattr(ag.policy.network, 'looped', False) and ag.policy.frame_skip != stride)):
        raise ValueError('Incompatible actor, batch size, stride or observation mask')
      other = decoder_table(ag.embed_controller)
      if not all(jax.tree.leaves(jax.tree.map(np.array_equal, other, table))):
        raise ValueError('Mismatched controller decoding')
      self.windows.append(pages.windows(i))
      self.keep.append(np.zeros(len(p), bool))
    self.shared = PanelBuffers(
        pages, ctx.RawArray('H', 2 * stride * pages.starts[-1]), table, self.config,
        any(a.observation_filter.require_timing for a in self.agents),
        any(a.observation_filter.require_status for a in self.agents))
    self.commands = self.shared.commands()
    self.active = set(range(len(self.agents)))
    self.next_tick = 0
    self.pending = False

  def pop(self, tick, active=None):
    """Publish available controls. The original batch shape and RNG stay fixed."""
    if tick != self.next_tick or self.pending:
      raise ValueError('Out-of-order control request')
    if active is not None:
      active = set(active)
      if not self.active.issuperset(active):
        raise ValueError('Cannot reactivate a retired actor')
      self.active = active
    pending = {}
    for i in sorted(self.active):
      ag, keep = self.agents[i], self.keep[i]
      pending[i] = [ag.pop_queued_action(keep if tick+j else ~keep)
                    for j in range(self.stride)]
    host = jax.device_get({i: [step.controller_state for step in batch]
                           for i, batch in pending.items()})
    starts = self.shared.pages.starts
    for i, batch in host.items():
      target = self.commands[:, :, starts[i]:starts[i+1]]
      for t, step in enumerate(batch):
        target[0, t] = step.buttons
        target[1, t] = step.main_stick
    self.pending = True
    return pending

  def submit(self, tick):
    if tick != self.next_tick or not self.pending:
      raise ValueError('No corresponding control request')
    page = (tick // self.stride) % 2
    for i in sorted(self.active):
      self.agents[i].push_observation_page(self.windows[i][page], tick, self.stride)
    self.pending = False
    self.next_tick += self.stride
