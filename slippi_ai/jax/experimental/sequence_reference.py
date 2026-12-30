"""Offline, cross-fitted references for sliding controller codes. No policy parameters."""

import jax
import jax.numpy as jnp
import numpy as np
import optax

SEED = 70061
VOCAB = 128
HISTORY = 18
LENGTH = 12
FIRST = 24
ACTIONS = 84
WIDTH = 256
FEATURES = 13


def fold(game):
  """One fold per canonical parent, unaffected by source, POV, phase or clipping."""
  # Invertible 32-bit mix. IDs fit the catalog's signed 32-bit range.
  z = jnp.asarray(game, jnp.uint32) ^ jnp.uint32(SEED)
  z = (z ^ (z >> 16)) * jnp.uint32(0x7feb352d)
  z = (z ^ (z >> 15)) * jnp.uint32(0x846ca68b)
  return ((z ^ (z >> 16)) & 1).astype(jnp.int32)


def slices(x, offsets):
  index = FIRST + jnp.arange(ACTIONS)[:, None] + offsets
  return x[:, index].reshape(x.shape[0], ACTIONS, -1)


def targets(x):
  return slices(x, jnp.arange(LENGTH))


def history(x):
  return slices(x, jnp.arange(-HISTORY, 0))


def vocabulary_ids(x, centers):
  # Squared Euclidean distance, dropping the term common to all centroids.
  scores = jnp.sum(centers**2, -1) - 2. * jnp.matmul(
      x, centers.T, precision=jax.lax.Precision.HIGHEST)
  return jnp.argmin(scores, axis=-1)


@jax.jit
def _epoch(centers, sample):
  def accumulate(totals, x):
    sums, counts, residual = totals
    k = vocabulary_ids(x, centers)
    mask = jax.nn.one_hot(k, VOCAB, dtype=x.dtype)
    sums += jnp.matmul(mask.T, x, precision=jax.lax.Precision.HIGHEST)
    return (sums, counts + mask.sum(0), residual + ((x-centers[k])**2).sum()), None
  (sums, counts, error), _ = jax.lax.scan(
      accumulate, (jnp.zeros_like(centers), jnp.zeros(VOCAB), jnp.float32(0.)),
      sample.reshape(-1, 32768, sample.shape[-1]))
  return jnp.where(counts[:,None] > 0, sums / jnp.maximum(counts[:,None], 1.), centers), counts, error/sample.shape[0]


def fit(sample, iterations=24):
  """Seed on a subset with k-means++, then use the entire sample for Lloyd steps."""
  rng = np.random.default_rng(SEED)
  if len(sample) % 32768 or sample.shape[1] != LENGTH * FEATURES or not np.isfinite(sample).all():
    raise ValueError('Expected finite blocks of complete controller sequences')
  pool = sample[rng.choice(len(sample), min(65536, len(sample)), replace=False)]
  x = pool[0]
  d = np.full(len(pool), np.inf, np.float64)
  initial = []
  for _ in range(VOCAB):
    initial.append(x)
    d = np.minimum(d, np.sum((pool - x)**2, -1))
    x = pool[rng.choice(len(d), p=d/d.sum())]
  centers = jax.device_put(np.stack(initial))
  sample = jax.device_put(sample)
  for i in range(iterations):
    centers, counts, inertia = _epoch(centers, sample)
    if i in (0, 1, 4, 9, iterations-1):
      print('vocabulary iteration', i+1, 'mean SSE', float(inertia),
            'minimum population', int(counts.min()), 'largest share', float(counts.max()/counts.sum()))
  if int(counts.min()) == 0:
    raise ValueError('Unused sequence centroid')
  return centers


def init(seed=SEED):
  rng = np.random.default_rng(seed)
  def dense(fan, width):
    w = rng.normal(0, fan**-.5, (fan, width)).astype(np.float32)
    return jnp.asarray(w), jnp.zeros(width)
  core = dict(history=dense(HISTORY*FEATURES, WIDTH), hidden=dense(WIDTH, WIDTH),
              output=dense(WIDTH, VOCAB))
  # Independent optimization, matching initial controller branch and output.
  ctx = dict(action=jnp.asarray(rng.normal(0,.25,(512,24)).astype('f')),
             character=jnp.asarray(rng.normal(0,.25,(33,8)).astype('f')),
             player=dense(6 * (19+24+8), 128), player_out=dense(128, 64),
             scene=dense(64*3+33, WIDTH))
  return jax.tree.map(lambda a:jnp.stack([a,a]), (core,dict(core, **ctx)))


def linear(params, x):
  w,b = params
  return (x.astype(jnp.bfloat16) @ w.astype(jnp.bfloat16)).astype(jnp.float32) + b


def observations(p, players, stage):
  """Order is self, ally, opponents. No port numbers or demonstrated actions."""
  scales = jnp.array([4,1,80,60,120,1,3,1,60,1,4,4,4,4,4,1,30,10,30])
  numeric = jnp.clip(players[...,2:].astype(jnp.float32) / scales, -5., 5.)
  char = p['character'][players[...,0].astype(jnp.int32).clip(0,32)]
  action = p['action'][players[...,1].astype(jnp.int32).clip(0,511)]
  x = jnp.concatenate([numeric,char,action], -1)
  x = jnp.where(players[...,2:3]>0, x, 0.)
  # Six decision observations through and including k. Never fill with future rows.
  x = jnp.pad(x, ((0,0),(5,0),(0,0),(0,0)))
  x = x[:,jnp.arange(14)[:,None]+jnp.arange(6)]
  x = x.swapaxes(2,3).reshape(players.shape[0],14,4,-1)
  h = jax.nn.silu(linear(p['player'], x))
  h = jax.nn.silu(linear(p['player_out'], h))
  h = jnp.where(players[...,2:3]>0, h, 0.)
  stage = jnp.broadcast_to(jax.nn.one_hot(stage,33)[:,None], (*h.shape[:2],33))
  return linear(p['scene'], jnp.concatenate([h[:,:,0],h[:,:,1],h[:,:,2]+h[:,:,3],stage],-1))


def predict(p, controls, players, stage):
  context = history(controls)
  def classifier(params, scene):
    h = linear(params['history'],context)
    if scene is not None:
      h = h + jnp.repeat(scene, 6, axis=1)
    h = jax.nn.silu(linear(params['hidden'],jax.nn.silu(h)))
    return linear(params['output'],h)
  return classifier(p[0],None), classifier(p[1],observations(p[1], players,stage))


def errors(p, controls, players, stage, code):
  logits = predict(p,controls,players,stage)
  def per_model(z):
    return optax.softmax_cross_entropy_with_integer_labels(z,code), jnp.argmax(z,-1)==code
  return tuple(per_model(z) for z in logits)


def evaluate(params, centers, batch, training):
  codes = vocabulary_ids(targets(batch.controls),centers)
  by_fold = jax.vmap(lambda p:errors(p,batch.controls,batch.players,batch.stage,codes))(params)
  assignment = fold(batch.game) if training else 1-fold(batch.game)
  take = lambda v:v[assignment,jnp.arange(len(assignment))]
  (hn,ha),(fn,fa) = jax.tree.map(take,by_fold)
  return codes,hn,fn,ha,fa


def optimizer(steps):
  lr=optax.warmup_cosine_decay_schedule(1.e-4, .002, min(100,steps//5), steps, .00025)
  return optax.adamw(lr, weight_decay=.001)


def trainer(opt):
  @jax.jit
  def update(params, state, centers, batch):
    def objective(weights):
      _,hn,fn,ha,fa=evaluate(weights,centers,batch,True)
      masks = batch.complete[None] & (fold(batch.game)[None,:,None]==jnp.arange(2)[:,None,None])
      n = jnp.maximum(masks.sum((1,2)),1)
      stats = jnp.stack([(masks*x).sum((1,2))/n for x in (hn,fn,ha,fa)])
      return stats[:2].sum(),stats
    (_,stats),grad=jax.value_and_grad(objective,has_aux=True)(params)
    updates,state=opt.update(grad,state,params)
    return optax.apply_updates(params,updates), state, stats
  return update


@jax.jit
def score(params, centers, batch):
  code,hn,fn,ha,fa=evaluate(params,centers,batch,False)
  gap=jnp.where(batch.complete, hn-fn, 0.)
  masks = batch.complete[None] & (fold(batch.game)[None,:,None]==jnp.arange(2)[:,None,None])
  stats=jnp.stack([masks.sum((1,2)),*[(masks*x).sum((1,2)) for x in (hn,fn,ha,fa)]])
  return gap, code.astype(jnp.uint8), stats
