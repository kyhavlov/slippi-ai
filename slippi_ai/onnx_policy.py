"""Local doubles inference in groups of up to three bots. No JAX or checkpoint deserialization."""

from collections import deque
import json
import logging
import operator

import numpy as np
import onnxruntime as ort

from slippi_ai import observations
from slippi_ai.action_space import custom_v1
from slippi_ai.controller_lib import neutral_controller
from slippi_ai.policy_types import SampleOutputs


GPU_PROVIDERS = {'cuda': 'CUDAExecutionProvider', 'directml': 'DmlExecutionProvider'}


def gpu_available(device):
  # ONNX Runtime lists compiled providers even on machines without a usable
  # GPU. Run Relu(X) on two floats with CPU fallback disabled. This serialized
  # graph (IR 8, opset 13) has no parameters and needs no model download.
  probe = (
      b'\x08\x08:7\n\x0c\n\x01X\x12\x01Y"\x04Relu\x12\x05probe'
      b'Z\x0f\n\x01X\x12\n\n\x08\x08\x01\x12\x04\n\x02\x08\x02b'
      b'\x0f\n\x01Y\x12\n\n\x08\x08\x01\x12\x04\n\x02\x08\x02B\x04\n\x00\x10\r')
  if GPU_PROVIDERS[device] not in ort.get_available_providers():
    return False
  try:
    runtime = session(probe, device, threads=1, gpu_only=True)
    output, = runtime.run(None, {'X': np.array([-1., 1.], dtype=np.float32)})
    return np.array_equal(output, [0., 1.])
  except Exception as exc:
    logging.info('GPU check failed for %s: %s', device, exc)
    return False


def session(path, device='auto', threads=2, *, gpu_only=False):
  available = ort.get_available_providers()
  if device == 'auto':
    choices = [key for key, provider in GPU_PROVIDERS.items() if provider in available]
    choices.append('cpu')
  elif device in (*GPU_PROVIDERS, 'cpu'):
    choices = [device]
  else:
    raise ValueError(f'Unknown device {device}')

  for choice in choices:
    provider = GPU_PROVIDERS.get(choice, 'CPUExecutionProvider')
    if provider not in available:
      raise RuntimeError(f'{provider} is unavailable in this copy of ONNX Runtime')
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.add_session_config_entry('session.intra_op.allow_spinning', '0')
    if gpu_only:
      options.add_session_config_entry('session.disable_cpu_ep_fallback', '1')
    settings = {}
    if choice == 'cuda':
      settings = {'use_tf32': 0, 'cudnn_conv_algo_search': 'HEURISTIC'}
    elif choice == 'directml':
      options.enable_mem_pattern = False
      options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    # A provider can be compiled in even when the host has no matching GPU.
    # Do not silently satisfy a forced GPU request with CPU inference.
    try:
      source = path if isinstance(path, bytes) else str(path)
      model = ort.InferenceSession(source, options, providers=[(provider, settings)],
                                   enable_fallback=False)
      if model.get_providers()[0] != provider:
        raise RuntimeError(f'{provider} did not initialize')
      return model
    except (RuntimeError, ValueError, OSError, ort.capi.onnxruntime_pybind11_state.Fail,
            ort.capi.onnxruntime_pybind11_state.RuntimeException) as exc:
      if device != 'auto' or choice == 'cpu':
        raise
      logging.warning('Cannot start %s, trying next provider: %s', provider, exc)


class ObservationWindow:
  """Keep the six most recent filtered POSTs in the exported field order."""

  def __init__(self, fields):
    values, bits = [], []
    self.clamp = []
    self.check = []
    for path, dtype, rule, size in fields:
      if any(not key.isidentifier() or key.startswith('_') for key in path.split('.')):
        raise ValueError(f'Invalid observation field {path!r}')
      if dtype == 'uint32':
        bits.append(path)
        continue
      if rule == 'CLAMP':
        self.clamp.append((len(values), size))
      elif rule == 'ERROR':
        self.check.append((len(values), size, path))
      elif rule not in ('EMPTY', 'RAW'):
        raise ValueError(f'Unsupported encoding {rule}')
      values.append(path)
    self.values = operator.attrgetter(*values)
    self.bits = operator.attrgetter(*bits)
    self.data = np.zeros((len(values), 6, 3), np.float32)
    self.raw = np.zeros((len(bits), 6, 3), np.int32)
    self.valid = np.zeros((6, 3), bool)

  def append(self, game, reset):
    if reset:
      self.valid.fill(False)
    for buf in (self.data, self.raw):
      buf[:, :-1] = buf[:, 1:]
    self.valid[:-1] = self.valid[1:]
    self.valid[-1] = True
    values = self.data[:, -1]
    values[:] = self.values(game)
    self.raw[:, -1] = np.asarray(self.bits(game), np.uint32).view(np.int32)
    for i, size in self.clamp:
      np.clip(values[i], 0, size - 1, out=values[i])
    for i, size, key in self.check:
      if np.any((values[i] < 0) | (values[i] >= size)):
        raise ValueError(f'Invalid {key}: {values[i]}')


def model_config(runtime):
  from melee import Character
  config = json.loads(runtime.get_modelmeta().custom_metadata_map['slippi'])
  if config['version'] != 1:
    raise ValueError('Unsupported local doubles model version')
  characters = config['characters']
  if (not isinstance(characters, list) or not characters
      or not all(isinstance(c, str) and c.upper() in Character.__members__ for c in characters)):
    raise ValueError('Invalid character roster in this model')
  config['characters'] = list(dict.fromkeys(c.lower() for c in characters))
  return config


class Agent:
  """One game, three synchronized perspectives. The caller owns the delay FIFO."""

  delay = 19
  width = 3

  def __init__(self, path, device='auto', threads=2, seed=None, *, runtime=None):
    self.model = runtime if runtime is not None else session(path, device, threads)
    self.config = model_config(self.model)
    self.window = ObservationWindow(self.config['fields'])
    self.filter = observations.ObservationFilter(
        observations.config_from_checkpoint(self.config),
        require_timing=True, require_status=True)
    self.embed_controller = custom_v1.Config.default().create_bucketer()
    neutral = self.embed_controller.bucket(neutral_controller((3,)))
    self.dummy_sample_outputs = SampleOutputs(neutral, ())
    self.history = np.zeros((self.delay, 3, 2), np.int32)
    self.history[:] = np.stack(neutral, axis=-1)
    self.pending = deque()
    self.rng = np.random.default_rng(seed)
    shapes = {item.name: item.shape for item in self.model.get_inputs()}
    self.inputs = dict(
        observations=self.window.data, bits=self.window.raw, valid=self.window.valid,
        history=self.history, kv=np.zeros(shapes['kv'], np.float32),
        mask=np.zeros(shapes['mask'], bool), reset=np.ones(3, bool),
        noise=np.zeros((4, 3, sum(self.embed_controller.axis_sizes)), np.float32))
    for key, value in self.inputs.items():
      if list(value.shape) != shapes[key]:
        raise ValueError(f'Unexpected ONNX shape for {key}: {shapes[key]}')
    logging.info('Step %d, T=%g, %s', self.config['step'], self.config['temperature'],
                 self.model.get_providers())
    self._predict()  # Warm up before starting Dolphin. Discard outputs.

  def _predict(self):
    actions, kv, mask, logits = self.model.run(None, self.inputs)
    if not np.isfinite(logits).all() or not np.isfinite(kv).all():
      raise FloatingPointError('Nonfinite ONNX policy outputs')
    return actions, kv, mask, logits

  def start(self):
    pass

  def stop(self):
    pass

  def step_undelayed(self, game, needs_reset):
    reset = bool(needs_reset[0])
    if not np.all(needs_reset == reset):
      raise ValueError('All local players must reset together')
    self.window.append(self.filter.filter(game, needs_reset), reset)
    if reset:
      self.inputs['reset'].fill(True)
      self.history[:] = np.stack(self.dummy_sample_outputs.controller_state, axis=-1)
      # Match the live JAX clock on a mid-block rematch. Keep the remaining
      # slots neutral, then start the new cache on the next decision.
      self.pending = deque([self.dummy_sample_outputs] * len(self.pending))
    if not self.pending:
      noise = self.inputs['noise']
      noise[:] = self.rng.gumbel(size=noise.shape)
      actions, kv, mask, logits = self._predict()
      self.inputs.update(kv=kv, mask=mask)
      self.inputs['reset'].fill(False)
      self.history[:-4] = self.history[4:]
      self.history[-4:] = actions
      for command, scores in zip(actions, logits, strict=True):
        encoded = custom_v1.ControllerV1(*command.astype(np.uint16).T)
        self.pending.append(SampleOutputs(encoded, scores))
    return self.pending.popleft()
