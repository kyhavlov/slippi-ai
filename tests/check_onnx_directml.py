"""Check the DirectML export rewrite in the optional ONNX export environment."""
import unittest

import numpy as np
import onnx
from onnx import helper, numpy_helper
import onnxruntime as ort

from slippi_ai.jax.onnx_directml import flatten_matmuls


def matmul_model(left, right):
  def tensor(name, shape):
    return helper.make_tensor_value_info(name, onnx.TensorProto.FLOAT, shape)

  inputs = [tensor('left', left.shape)]
  weights = []
  if right.ndim == 2:
    weights.append(numpy_helper.from_array(right, 'right'))
  else:
    inputs.append(tensor('right', right.shape))
  output = tensor('result', (*left.shape[:-1], right.shape[-1]))
  graph = helper.make_graph(
      [helper.make_node('MatMul', ['left', 'right'], ['result'])],
      'projection_or_attention', inputs, [output], initializer=weights)
  return helper.make_model(graph, opset_imports=[helper.make_opsetid('', 20)], ir_version=10)


class DirectMLExportTest(unittest.TestCase):
  def test_projection_and_attention_preserve_batch_order_and_shape(self):
    rng = np.random.default_rng(7)
    left = rng.standard_normal((2, 3, 4, 5, 6), dtype=np.float32)
    for shape, rank in [((6, 7), 2), ((2, 3, 4, 6, 7), 3)]:
      with self.subTest(shape=shape):
        right = rng.standard_normal(shape, dtype=np.float32)
        model = matmul_model(left, right)
        flatten_matmuls(model)
        onnx.checker.check_model(model, full_check=True)
        graph = onnx.shape_inference.infer_shapes(model).graph
        ranks = {v.name: len(v.type.tensor_type.shape.dim) for v in graph.value_info}
        ranks.update({v.name: len(v.dims) for v in graph.initializer})
        product, = (node for node in graph.node if node.op_type == 'MatMul')
        self.assertEqual([ranks[name] for name in product.input], [rank, rank])

        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        session = ort.InferenceSession(model.SerializeToString(), options,
                                       providers=['CPUExecutionProvider'])
        feeds = {'left': left}
        if right.ndim > 2:
          feeds['right'] = right
        actual, = session.run(None, feeds)
        np.testing.assert_allclose(actual, left @ right, atol=1e-6, rtol=1e-5)

  def test_different_batch_axes_cannot_be_flattened_together(self):
    model = matmul_model(np.ones((2, 3, 4, 5, 6), np.float32),
                         np.ones((2, 1, 4, 6, 7), np.float32))
    with self.assertRaisesRegex(ValueError, 'Unsupported broadcast'):
      flatten_matmuls(model)


if __name__ == '__main__':
  unittest.main()
