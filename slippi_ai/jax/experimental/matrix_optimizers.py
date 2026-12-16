"""Explicit opt-ins for matrix optimizer experiments.

Imitation uses Optax Muon or SinkSGD on hidden kernels only. The older RL
Muon option has a different update rule and applies to the full policy.
"""

from flax import nnx
import jax
import jax.numpy as jnp
import optax

from slippi_ai.jax import networks, sinksgd


def validate(config):
  if config.policy_optimizer not in ('adamw', 'muon', 'sinksgd'):
    raise ValueError('policy_optimizer must be adamw, muon, or sinksgd')
  if config.muon_learning_rate is None:
    if config.policy_optimizer == 'muon':
      raise ValueError('muon_learning_rate is required when using Muon')
  elif not 0 < config.muon_learning_rate < float('inf'):
    raise ValueError('muon_learning_rate must be finite and positive')


def validate_restore(config, saved):
  if config.policy_optimizer != saved.policy_optimizer:
    raise ValueError('Policy optimizer must match the restored checkpoint')
  if config.policy_optimizer == 'sinksgd':
    sink_config = config.sinksgd
    saved_sink = saved.sinksgd
    if (
      sink_config.state_precision != saved_sink.state_precision
      or sink_config.spectral_normalization != saved_sink.spectral_normalization
    ):
      raise ValueError('SinkSGD state layout must match the restored checkpoint')


def hidden_kernel_labels(policy, optimizer_name: str):
  hidden_kernels = set()
  for path, module in nnx.iter_graph(policy):
    if path[:1] not in (('network',), ('_controller_head',)):
      continue
    if isinstance(module, (networks.LSTMCell, networks.ResBlock)):
      for local_path, _ in nnx.to_flat_state(nnx.state(module, nnx.Param)):
        if local_path[-1] == 'kernel':
          hidden_kernels.add(path + local_path)
  if not hidden_kernels:
    raise ValueError(f'{optimizer_name} requires LSTM or residual feed-forward policy kernels')
  return nnx.map_state(
    lambda path, _: optimizer_name if path in hidden_kernels else 'adamw',
    nnx.state(policy, nnx.Param),
  )


def partition(policy, config, adamw, schedule):
  if config.policy_optimizer == 'sinksgd':
    rate = schedule(config.sinksgd.learning_rate)
    hidden_optimizer = sinksgd.optimizer(config.sinksgd, rate)
  else:
    rate = schedule(config.muon_learning_rate)
    hidden_optimizer = optax.contrib.muon(
      learning_rate=rate, weight_decay=config.weight_decay, mu_dtype=jnp.float32
    )
  return optax.partition(
    {config.policy_optimizer: hidden_optimizer, 'adamw': adamw},
    hidden_kernel_labels(policy, config.policy_optimizer),
  )


def rl_muon(learning_rate):
  """PufferLib Muon for Flax kernels, with FP32 momentum and orthogonalization.

  Matches PufferLib 42f70d6: Nesterov momentum .95, norm cap 1.5, no decay,
  and five Newton–Schulz iterations. Vectors retain the Nesterov update.
  Flax's output axis is last, transposed relative to PyTorch linear kernels.
  https://github.com/PufferAI/PufferLib/blob/42f70d6932c30ac977736f861006809c50168ba9/pufferlib/muon.py
  """
  coefficients = (
    (4.0848, -6.8946, 2.9270),
    (3.9505, -6.3029, 2.6377),
    (3.7418, -5.5913, 2.3037),
    (2.8769, -3.1427, 1.2046),
    (2.8366, -3.0525, 1.2012),
  )
  momentum = optax.trace(0.95, nesterov=True, accumulator_dtype=jnp.float32)

  def orthogonalize(update):
    if update.ndim < 2:
      return update
    matrix = update.astype(jnp.float32).reshape(-1, update.shape[-1])
    transposed = matrix.shape[0] > matrix.shape[1]
    x = matrix.T if transposed else matrix
    x /= jnp.maximum(jnp.linalg.norm(x), 1e-7)
    for a, b, c in coefficients:
      gram = jnp.matmul(x, x.T, precision=jax.lax.Precision.HIGHEST)
      polynomial = b * gram + c * jnp.matmul(gram, gram, precision=jax.lax.Precision.HIGHEST)
      x = a * x + jnp.matmul(polynomial, x, precision=jax.lax.Precision.HIGHEST)
    x = x.T if transposed else x
    scale = max(1, matrix.shape[1] / matrix.shape[0]) ** 0.5
    return (x * scale).reshape(update.shape)

  def update_fn(updates, state, params=None):
    updates = jax.tree.map(lambda g: g.astype(jnp.float32), updates)
    clip = jnp.minimum(1, 1.5 / (optax.tree.norm(updates) + 1e-6))
    updates = jax.tree.map(lambda g: g * clip, updates)
    updates, state = momentum.update(updates, state, params)
    return jax.tree.map(orthogonalize, updates), state

  return optax.chain(
    optax.GradientTransformation(momentum.init, update_fn),
    optax.scale_by_learning_rate(learning_rate),
  )
