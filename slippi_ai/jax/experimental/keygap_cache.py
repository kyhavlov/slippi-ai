"""Record unranked controller gaps for reuse with either Keygap curve.

An ordered file is valid only for the exact same corpus draws. Check each
read against the original recording, prefix, ports, valid mask and scores.
The learner always recomputes AWR from the *current* student's value head.
"""

import dataclasses
import hashlib
import json

import jax
import numpy as np


def ticket(batch, raw):
  m = batch.meta
  h = hashlib.blake2b(digest_size=16)
  h.update(b'\0'.join(str(x).encode() for x in m.info.meta.slp_md5))
  for field in (m.start, m.end, m.info.main_player_index, m.info.teammate_index,
                m.info.opponent_order, batch.frames.action_valid):
    h.update(np.ascontiguousarray(field).tobytes())
  h.update(raw)
  return h.digest()


class GapFile:
  """One immutable record per update, indexed by the optimizer step."""

  def __init__(self, stream, identity, step, shape, writing):
    self.stream = stream
    self.shape = shape
    self.size = int(np.prod(shape)) * 4
    header = json.dumps(dict(schema=1, **identity, shape=shape),
                        sort_keys=True, default=str).encode() + b'\n'
    if writing and step == 0:
      stream.write(header)
    elif stream.readline() != header:
      raise ValueError('Keygap cache does not match the schedule or predictors')
    offset = len(header) + step * (self.size + 16)
    if step and stream.seek(0, 2) < offset:
      raise ValueError('Keygap cache ends before the requested optimizer step')
    stream.seek(offset)

  def write(self, batch, gap):
    if gap.shape != self.shape:
      raise ValueError('Unexpected Keygap batch shape')
    raw = np.asarray(gap, dtype='<f4').tobytes()
    self.stream.write(ticket(batch, raw))
    self.stream.write(raw)

  def read(self, batch):
    expected = self.stream.read(16)
    raw = self.stream.read(self.size)
    if len(raw) != self.size or expected != ticket(batch, raw):
      raise ValueError('Missing, corrupt or misaligned Keygap batch')
    return jax.device_put(np.frombuffer(raw, dtype='<f4').reshape(self.shape))


def open_cache(config, schedule, step, stack):
  kg = config.keygap
  if not (kg.save_scores or kg.load_scores):
    return None
  if bool(kg.save_scores) == bool(kg.load_scores) or kg.blind_reference or not (
      kg.reference and kg.history):
    raise ValueError('Use one cache path with controller-history Keygap')
  mode = ('r+b' if step else 'x+b') if kg.save_scores else 'rb'
  stream = stack.enter_context(open(kg.save_scores or kg.load_scores, mode))
  identity = dict(schedule=schedule, reference=kg.reference, history=kg.history,
                  delay=config.policy.delay, skip=config.policy.frame_skip,
                  embed=dataclasses.asdict(config.embed), observation=dataclasses.asdict(config.observation),
                  controller_head=config.controller_head)
  shape = (config.data.batch_size, config.data.unroll_length)
  cache = GapFile(stream, identity, step, shape, bool(kg.save_scores))
  if kg.sequence_scores:
    seq = stack.enter_context(open(kg.sequence_scores, 'rb'))
    cache.sequence = SequenceFile(seq, schedule, kg.sequence_fingerprint, step, shape, False)
  return cache


class SequenceFile:
  """FP32 sequence gaps and packed eligibility in the original draw order."""

  def __init__(self, stream, schedule, fingerprint, step, shape, writing):
    if (len(fingerprint) != 64 or any(c not in '0123456789abcdef' for c in fingerprint)
        or step < 0):
      raise ValueError('Invalid sequence fingerprint or cache offset')
    self.stream = stream
    self.shape = shape
    self.count = int(np.prod(shape))
    self.size = 4 * self.count + (self.count + 7) // 8
    header = json.dumps(dict(schema='sequence-1', schedule=schedule,
                             scorer=fingerprint, shape=shape), sort_keys=True).encode() + b'\n'
    if writing and not step:
      stream.write(header)
    elif stream.readline() != header:
      raise ValueError('Sequence cache does not match the draw schedule or scorer')
    offset = len(header) + step * (16 + self.size)
    if step and stream.seek(0, 2) < offset:
      raise ValueError('Sequence cache ends before resume step')
    stream.seek(offset)

  def write(self, batch, gap, complete):
    gap = np.asarray(gap, dtype='<f4')
    complete = np.asarray(complete, dtype=bool)
    if (gap.shape != self.shape or complete.shape != self.shape
        or not np.isfinite(gap).all() or np.any(gap[~complete] != 0)
        or np.any(complete & ~batch.frames.action_valid[:, -self.shape[1]:])):
      raise ValueError('Invalid sequence scores or eligibility')
    raw = gap.tobytes() + np.packbits(complete).tobytes()
    self.stream.write(ticket(batch, raw))
    self.stream.write(raw)

  def read(self, batch):
    expected = self.stream.read(16)
    raw = self.stream.read(self.size)
    if len(raw) != self.size or ticket(batch, raw) != expected:
      raise ValueError('Missing, corrupt or misaligned sequence scores')
    gaps = np.frombuffer(raw, '<f4', count=self.count).reshape(self.shape)
    bits = np.frombuffer(raw, 'u1', offset=self.count * 4)
    mask = np.unpackbits(bits, count=self.count).reshape(self.shape).astype(bool)
    return jax.device_put((gaps, mask))
