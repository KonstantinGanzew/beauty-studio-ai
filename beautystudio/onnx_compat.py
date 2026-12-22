"""Equivalent ONNX layout rewrites for DirectML's four-dimensional GEMM limit.

Weights and arithmetic are unchanged. Only a broadcast 2-D by N-D MatMul (or the
reverse) is reshaped to a batch of matrices, multiplied, then restored. Batched
MatMul on both operands is deliberately not rewritten: its broadcasting differs.
"""
from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper, shape_inference


def lower_broadcast_matmul(model: onnx.ModelProto) -> tuple[onnx.ModelProto, int]:
    model = shape_inference.infer_shapes(model, data_prop=True)
    ranks = {value.name: len(value.type.tensor_type.shape.dim)
             for value in [*model.graph.input, *model.graph.value_info, *model.graph.output]}
    ranks.update({value.name: len(value.dims) for value in model.graph.initializer})
    occupied = {name for node in model.graph.node for name in [*node.input, *node.output]}
    nodes, rewritten = [], 0
    for node in model.graph.node:
        rank_a, rank_b = (ranks.get(name, 0) for name in node.input) if node.op_type == "MatMul" else (0, 0)
        if not ((rank_a == 2 and rank_b > 4) or (rank_b == 2 and rank_a > 4)):
            nodes.append(node)
            continue
        prefix = f"BeautyStudio_MatMul_{rewritten}_"
        if any(name.startswith(prefix) for name in occupied):
            raise ValueError("The graph has already been modified or contains conflicting names.")
        stacked, matrix = (node.input[1], node.input[0]) if rank_b > 4 else (node.input[0], node.input[1])
        rank = max(rank_a, rank_b)

        def constant(name, values):
            full = prefix + name
            model.graph.initializer.append(numpy_helper.from_array(np.array(values, dtype=np.int64), full))
            return full

        def operation(op, inputs, name, **attrs):
            output = prefix + name
            nodes.append(helper.make_node(op, inputs, [output], name=output, **attrs))
            return output

        stacked_shape = operation("Shape", [stacked], "stacked_shape")
        matrix_shape = operation("Shape", [matrix], "matrix_shape")
        tail = operation("Gather", [stacked_shape, constant("tail_indexes", [-2, -1])], "tail", axis=0)
        flattened_shape = operation("Concat", [constant("minus_one", [-1]), tail], "flat_shape", axis=0)
        flat = operation("Reshape", [stacked, flattened_shape], "flat")
        product = operation("MatMul", [matrix, flat] if rank_b > 4 else [flat, matrix], "product")
        leading = operation("Gather", [stacked_shape, constant("leading_indexes", list(range(rank - 2)))], "leading", axis=0)
        rows_shape = matrix_shape if rank_b > 4 else stacked_shape
        cols_shape = stacked_shape if rank_b > 4 else matrix_shape
        rows = operation("Gather", [rows_shape, constant("row_index", [-2])], "rows", axis=0)
        cols = operation("Gather", [cols_shape, constant("col_index", [-1])], "cols", axis=0)
        restored_shape = operation("Concat", [leading, rows, cols], "restored_shape", axis=0)
        nodes.append(helper.make_node("Reshape", [product, restored_shape], list(node.output), name=node.name))
        rewritten += 1
    del model.graph.node[:]
    model.graph.node.extend(nodes)
    onnx.checker.check_model(model)
    return model, rewritten


def prepare(source: Path, destination: Path) -> int:
    model, count = lower_broadcast_matmul(onnx.load(source))
    if not count:
        raise ValueError("Expected LaMa's high-rank MatMul nodes were not found.")
    metadata = model.metadata_props.add()
    metadata.key = "beautystudio.modification"
    metadata.value = (
        "Beauty Studio AI: DirectML MatMul layout rewrite v1, 2026-12-21. "
        "Original LaMa by Roman Suvorov et al.; ONNX export by Carve, Apache-2.0. "
        "Learned weights unchanged; extra shape operations only. See THIRD_PARTY_NOTICES.md."
    )
    onnx.save(model, destination)
    return count
