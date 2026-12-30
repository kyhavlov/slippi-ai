"""NorMuon for looped policies, Flax (input, output) layout."""
import math

import jax
import jax.numpy as jnp
import optax


def parameter_name(path):
  # NNX appends a VariableState value field. Keep the module path.
  return '.'.join(str(k.key if hasattr(k, 'key') else k.name)
                  for k in path if getattr(k, 'name', None) != 'value')


def group(name, shape):
  """Explicit decoder/forecast readout exceptions for the four-pass actor."""
  if len(shape) != 2 or not name.endswith('.kernel'):
    return 'adam:non-dense'
  module = name[:-len('.kernel')]
  if module.split('.')[-1] in ('gate', 'beta', 'decay'):
    return 'adam:gate'
  if '._core.' in module:
    return 'adam:decoder-recurrence'
  if module.startswith('_controller_head.res_blocks.') and module.endswith('.encoder'):
    return 'adam:action-logits'
  if module in ('network.belief.mix', 'network.belief.readout'):
    return 'adam:belief-logits'
  # belief.out projects to the hidden vector. The reference calls this net.2.
  # Include both halves of the fused SwiGLU up map as one matrix.
  return 'normuon'


def orthogonalize(moment):
  """Five Newton–Schulz iterations with one BF16 rounding per addmm."""
  if moment.ndim != 2 or moment.dtype != jnp.float32:
    raise ValueError('Expected a single FP32 matrix')
  x = moment.astype(jnp.bfloat16)
  transpose = x.shape[0] > x.shape[1]
  if transpose:
    x = x.T
  norm = jnp.sqrt(jnp.square(x.astype(jnp.float32)).sum()).astype(x.dtype)
  x = x / jnp.maximum(norm, jnp.asarray(1e-7, x.dtype))

  def product(a, b):
    return jnp.matmul(a, b, preferred_element_type=jnp.float32)

  def step(_, x):
    gram = (x @ x.T).astype(jnp.bfloat16)
    transform = 2.0315 * product(gram, gram) - 4.775 * gram.astype(jnp.float32)
    y = product(transform.astype(x.dtype), x) + 3.4445 * x.astype(jnp.float32)
    return y.astype(x.dtype)

  x = jax.lax.fori_loop(0, 5, step, x)
  return (x.T if transpose else x).astype(jnp.float32)


def matrix_update(grad, mean, var, param, rate, wd, *, cautious=False):
  """Return an additive parameter update and both FP32 running moments."""
  mean = mean + 0.05 * (grad.astype(jnp.float32) - mean)
  d = orthogonalize(mean)
  # Each output is a column in Flax, a row in torch.nn.Linear.
  var = var + 0.05 * (jnp.square(d).mean(axis=0, keepdims=True) - var)
  u = d / (jnp.sqrt(var) + 1e-8)
  scale = (0.2 * math.sqrt(param.size)) / jnp.maximum(jnp.linalg.norm(u), 1e-10)
  # CWD (Chen et al., Algorithm 1) tests the final optimizer direction
  # before the negative LR. Orthogonalization can reverse individual signs.
  direction = u * scale
  decayed = jnp.where(direction * param >= 0, param, 0) if cautious else param
  return (-3 * rate) * (direction + (wd / 3) * decayed), mean, var


def split(adamw, rate, wd, *, cautious=False):
  """Keep the project's AdamW transform and counter for every ordinary leaf.

  First and second moments follow the policy tree. The second moments of
  NorMuon matrices have only one row. The optimizer name guards restores.
  """
  def separate(tree):
    pairs, spec = jax.tree_util.tree_flatten_with_path(tree)
    mask = [group(parameter_name(path), x.shape) == 'normuon' for path, x in pairs]
    leaves = [x for _, x in pairs]
    if not any(mask) or all(mask):
      raise ValueError('Expected a mix of dense hidden maps and ordinary weights')
    ordinary = tuple(x for x, is_matrix in zip(leaves, mask) if not is_matrix)
    return leaves, mask, ordinary, spec

  def init(params):
    leaves, mask, ordinary, spec = separate(params)
    state, *rest = adamw.init(ordinary)
    mu = jax.tree.map(jnp.zeros_like, params)
    nu = spec.unflatten([jnp.zeros((1, p.shape[1]), jnp.float32) if use else jnp.zeros_like(p)
                         for p, use in zip(leaves, mask)])
    return (optax.ScaleByAdamState(state.count, mu, nu), *rest)

  def update(grads, state, params):
    ps, mask, ordinary, spec = separate(params)
    gs, ms, vs = [spec.flatten_up_to(tree) for tree in (grads, state[0].mu, state[0].nu)]
    def select(xs):
      return tuple(x for x, use in zip(xs, mask) if not use)
    prior = (optax.ScaleByAdamState(state[0].count, select(ms), select(vs)), *state[1:])
    # A callable rate uses a unit AdamW transform with a live LR override.
    lr = rate(state[0].count) if callable(rate) else rate
    kwargs = dict(learning_rate=lr) if callable(rate) else {}
    updates, new_state = adamw.update(select(gs), prior, ordinary, **kwargs)
    adam, *rest = new_state
    iterator = iter(zip(updates, adam.mu, adam.nu, strict=True))
    result = [matrix_update(g, m, v, p, lr, wd, cautious=cautious) if use else next(iterator)
              for use, g, m, v, p in zip(mask, gs, ms, vs, ps, strict=True)]
    delta, mu, nu = map(spec.unflatten, zip(*result, strict=True))
    return delta, (optax.ScaleByAdamState(adam.count, mu, nu), *rest)

  return optax.GradientTransformation(init, update)
