"""Classical Dirichlet composition of donor gradients; this operation is not AI."""
from functools import lru_cache

import numpy as np


@lru_cache(maxsize=32)
def boundary_weights(shape, mask_bytes):
    support = np.frombuffer(mask_bytes, dtype=np.bool_).reshape(shape)
    if support[0].any() or support[-1].any() or support[:, 0].any() or support[:, -1].any():
        raise ValueError("Dirichlet support must have an observed one-pixel border.")
    points = np.argwhere(support)
    if len(points) < 1 or len(points) > 625:
        raise ValueError("Expected 1..625 unknown pixels.")
    index = {tuple(point): i for i, point in enumerate(points)}
    boundary = sorted({(int(y + dy), int(x + dx)) for y, x in points for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0))
                       if (y + dy, x + dx) not in index})
    edge_index = {point: i for i, point in enumerate(boundary)}
    matrix = np.eye(len(points), dtype=np.float64) * 4
    rhs = np.zeros((len(points), len(boundary)), np.float64)
    for (y, x), i in index.items():
        for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0)):
            neighbour = (y + dy, x + dx)
            if neighbour in index:
                matrix[i, index[neighbour]] = -1
            else:
                rhs[i, edge_index[neighbour]] += 1
    weights = np.linalg.solve(matrix, rhs)
    if not np.allclose(weights.sum(1), 1, atol=1e-12, rtol=0):
        raise RuntimeError("Invalid boundary interpolation weights.")
    weights.setflags(write=False)
    edges = np.asarray(boundary, dtype=np.int64)
    edges.setflags(write=False)
    return weights, edges


def harmonize(observed, support, donors):
    """Keep donor gradients and fit observed RGB boundary; hidden RGB is never read."""
    if (observed.dtype != np.uint8 or observed.ndim != 3 or observed.shape[2] != 3
            or support.dtype != bool or support.shape != observed.shape[:2]
            or donors.dtype != np.uint8 or donors.ndim != 4 or donors.shape[1:] != observed.shape or len(donors) == 0):
        raise ValueError("Expected RGB8 target/candidates and an aligned binary component.")
    weights, edges = boundary_weights(support.shape, support.tobytes())
    edge_y, edge_x = edges.T
    differences = observed[edge_y, edge_x].astype(np.float64)[None] - donors[:, edge_y, edge_x]
    correction = (weights @ differences.transpose(1, 0, 2).reshape(len(edges), -1)).reshape(int(support.sum()), len(donors), 3).transpose(1, 0, 2)
    output = np.broadcast_to(observed, donors.shape).copy()
    output[:, support] = np.rint(donors[:, support].astype(np.float64) + correction).clip(0, 255).astype(np.uint8)
    return output
