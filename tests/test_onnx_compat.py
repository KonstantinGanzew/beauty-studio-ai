import numpy as np
import onnx
import onnxruntime as ort
import pytest
from onnx import TensorProto, helper, numpy_helper

from beautystudio.onnx_compat import lower_broadcast_matmul


def graph(a, b):
    output = np.matmul(a, b)
    model = helper.make_model(helper.make_graph(
        [helper.make_node("MatMul", ["a", "b"], ["out"])], "test",
        [helper.make_tensor_value_info("a", TensorProto.FLOAT, a.shape)],
        [helper.make_tensor_value_info("out", TensorProto.FLOAT, output.shape)],
        initializer=[numpy_helper.from_array(b, "b")],
    ), opset_imports=[helper.make_opsetid("", 17)], ir_version=9)
    return model, output


@pytest.mark.parametrize("a_shape,b_shape,count", [
    ((3, 5), (2, 1, 4, 5, 7), 1),
    ((2, 1, 3, 5, 7), (7, 4), 1),
    ((3, 5), (2, 1, 3, 4, 5, 7), 1),
    ((2, 1, 3, 4, 5, 7), (7, 2), 1),
    ((2, 1, 4, 3, 5), (1, 2, 4, 5, 7), 0),
    ((3, 5), (5, 7), 0),
])
def test_layout_rewrite_preserves_nonsquare_broadcast_product(a_shape, b_shape, count):
    rng = np.random.default_rng(42)
    a = rng.normal(size=a_shape).astype(np.float32)
    b = rng.normal(size=b_shape).astype(np.float32)
    original, expected = graph(a, b)
    weight = original.graph.initializer[0].SerializeToString()
    converted, rewritten = lower_broadcast_matmul(original)
    assert rewritten == count
    assert converted.graph.initializer[0].SerializeToString() == weight
    onnx.checker.check_model(converted)
    session = ort.InferenceSession(converted.SerializeToString(), providers=["CPUExecutionProvider"])
    np.testing.assert_allclose(session.run(None, {"a": a})[0], expected, atol=1e-5)
