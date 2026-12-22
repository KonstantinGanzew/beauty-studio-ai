"""Developer diagnostic for the pinned LaMa ONNX graph."""
from collections import Counter

import onnx
from onnx import shape_inference

from beautystudio.model_store import model_path

model = onnx.load(model_path("heal"))
for value in model.graph.input:
    value.type.tensor_type.shape.dim[0].dim_value = 1
model = shape_inference.infer_shapes(model, data_prop=True)
shapes = {value.name: [dim.dim_value if dim.HasField("dim_value") else dim.dim_param
                      for dim in value.type.tensor_type.shape.dim]
          for value in [*model.graph.input, *model.graph.value_info, *model.graph.output]}
shapes.update({value.name: list(value.dims) for value in model.graph.initializer})
print("Operations", Counter(node.op_type for node in model.graph.node))
shown = 0
for node in model.graph.node:
    if node.op_type == "MatMul":
        if shown < 6:
            print(node.name, [(name, shapes.get(name)) for name in [*node.input, *node.output]])
        shown += 1
print("MatMul count:", shown)
