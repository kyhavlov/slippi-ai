"""LSTM scan with a batched recurrent weight gradient."""
import jax
import jax.numpy as jnp

from slippi_ai.jax import jax_utils


def update_cell(cell, gates, gate_fn=jax.nn.sigmoid, activation_fn=jnp.tanh):
  i, f, g, o = jnp.split(gates, 4, axis=-1)
  cell = gate_fn(f) * cell + gate_fn(i) * activation_fn(g)
  hidden = gate_fn(o) * activation_fn(cell)
  return cell, hidden


def _forward(projected, reset, initial, fresh, kernel, bias):
  def step(carry, frame):
    projection, resetting = frame
    cell, hidden = jax.tree.map(
        lambda zero, old: jax_utils.where(resetting, zero, old), fresh, carry)
    gates = projection + (hidden @ kernel + bias)
    carry = update_cell(cell, gates)
    return carry, (carry[1], cell, hidden, gates)

  final, (outputs, cells, hidden, gates) = jax.lax.scan(step, initial, (projected, reset))
  return (outputs, final), (cells, hidden, gates, reset, kernel)


@jax.custom_vjp
def _unroll(projected, reset, initial, fresh, kernel, bias):
  return _forward(projected, reset, initial, fresh, kernel, bias)[0]


def _backward(saved, gradient):
  cells, hidden, gates, reset, kernel = saved
  output_grad, final_grad = gradient

  def step(carry_grad, frame):
    dcell, dhidden = carry_grad
    cell, gate, resetting, dout = frame
    _, pullback = jax.vjp(update_cell, cell, gate)
    dcell, dgate = pullback((dcell, dhidden + dout))
    dhidden = dgate @ kernel.T
    carry_grad = jax.tree.map(
        lambda grad: jax_utils.where(resetting, jnp.zeros_like(grad), grad), (dcell, dhidden))
    return carry_grad, dgate

  initial_grad, gate_grad = jax.lax.scan(
      step, final_grad, (cells, gates, reset, output_grad), reverse=True)
  hidden = hidden.reshape(-1, hidden.shape[-1])
  gate_grad_flat = gate_grad.reshape(-1, gate_grad.shape[-1])
  # Only state gradients depend on the previous reverse step. Compute the
  # weight gradient once across time and batch, outside the reverse scan.
  return gate_grad, None, initial_grad, None, hidden.T @ gate_grad_flat, gate_grad_flat.sum(axis=0)


_unroll.defvjp(_forward, _backward)


def unroll(projected, reset, initial, fresh, kernel, bias):
  args = (projected, reset, initial, fresh, kernel, bias)
  axes = frozenset().union(
      *(jax.typeof(x).manual_axis_type.varying for x in jax.tree.leaves(args)))
  if axes:
    # The local weight gradient varies by shard. Cast before the custom VJP
    # so JAX sums the cotangents for replicated parameters on the way out.
    def cast(x):
      missing = axes - jax.typeof(x).manual_axis_type.varying
      return jax.lax.pcast(x, tuple(sorted(missing, key=repr)), to='varying') if missing else x
    args = jax.tree.map(cast, args)
  return _unroll(*args)
