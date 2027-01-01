"""Export-time DirectML compatibility for the fixed-shape doubles policy."""

import math

import numpy as np
import onnx


def flatten_matmuls(model: onnx.ModelProto) -> None:
  """Avoid five-dimensional MatMul in DirectML while retaining the original shapes."""
  graph = model.graph
  shapes = {
      value.name: tuple(d.dim_value for d in value.type.tensor_type.shape.dim)
      for value in (*graph.input, *graph.value_info, *graph.output)}
  shapes.update((value.name, tuple(value.dims)) for value in graph.initializer)

  # A previously converted model may have no value_info for intermediate
  # reshapes. Their output ranks are the lengths of their shape inputs.
  ranks = {name: len(shape) for name, shape in shapes.items()}
  for node in graph.node:
    if node.op_type == 'Reshape' and node.input[1] in shapes:
      ranks[node.output[0]], = shapes[node.input[1]]

  nodes = []

  def reshape(source, shape, output):
    name = output + '_shape'
    graph.initializer.append(onnx.numpy_helper.from_array(np.array(shape, np.int64), name))
    nodes.append(onnx.helper.make_node('Reshape', [source, name], [output], name=output + '_reshape'))
    return output

  for node in graph.node:
    if node.op_type != 'MatMul' or node.domain:
      nodes.append(node)
      continue
    left, right = node.input
    if max(ranks[left], ranks[right]) <= 4:
      nodes.append(node)
      continue
    a, b = shapes[left], shapes[right]
    output, = node.output
    if min(len(a), len(b)) < 2 or not all(a + b) or a[-1] != b[-2]:
      raise ValueError(f'Expected fixed matrix dimensions for {node.name}: {a}, {b}')
    if len(b) == 2:
      # Every row uses the same projection matrix.
      left = reshape(left, (math.prod(a[:-1]), a[-1]), output + '_rows')
    elif a[:-2] == b[:-2]:
      # Attention pairs the same batches on both sides. Never flatten
      # unequal batch axes, which would change ONNX broadcasting.
      batch = math.prod(a[:-2])
      left = reshape(left, (batch, *a[-2:]), output + '_lhs')
      right = reshape(right, (batch, *b[-2:]), output + '_rhs')
    else:
      raise ValueError(f'Unsupported broadcast in {node.name}: {a}, {b}')
    flat = output + '_flat'
    nodes.append(onnx.helper.make_node('MatMul', [left, right], [flat], name=node.name))
    reshape(flat, (*a[:-1], b[-1]), output)

  del graph.node[:]
  graph.node.extend(nodes)
