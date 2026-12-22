import numpy as np
import pytest

from training.multihead_candidate import MultiheadCandidate


@pytest.mark.parametrize("size", [384, 1024])
def test_fixed_export_rejects_other_sizes_before_any_gpu_or_cpu_execution(size):
    candidate = MultiheadCandidate.__new__(MultiheadCandidate)
    def forbidden(*args):
        raise AssertionError("Invalid dimensions must not reach runtime or trigger CPU recovery")
    candidate._run = forbidden
    candidate._to_cpu = forbidden
    with pytest.raises(ValueError, match="exactly 512x512"):
        candidate.predict_all(np.zeros((size, size, 3), np.float32), np.zeros((size, size), np.float32))
