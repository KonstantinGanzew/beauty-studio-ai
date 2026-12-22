from pathlib import Path

import numpy as np
import pytest

from training.blend_candidate import BlendCandidate


@pytest.mark.parametrize("image", [np.zeros((16, 16, 3), np.uint16),
                                   np.zeros((0, 16, 3), np.uint8), np.zeros((16, 16, 4), np.uint8)])
def test_blend_analysis_rejects_unsupported_inputs_before_session_use(image):
    with pytest.raises(ValueError, match="RGB8"):
        BlendCandidate.__new__(BlendCandidate).predict(image)


@pytest.mark.models
def test_real_blend_onnx_cpu_directml_agreement_and_execution_fallback(monkeypatch):
    directory = Path(__file__).resolve().parents[1] / "runs/modelscope-blend/onnx"
    if not (directory / "model-card.json").is_file():
        pytest.skip("Optional blend research model not exported")
    image = np.random.default_rng(16).integers(0, 256, (311, 219, 3), dtype=np.uint8)
    cpu = BlendCandidate(directory, "cpu")
    analysis, expected = cpu.predict(image)
    automatic = BlendCandidate(directory, "auto")
    gpu_analysis, actual = automatic.predict(image)
    assert np.array_equal(analysis, gpu_analysis)
    assert actual.shape == (512, 512, 3) and np.max(np.abs(actual - expected)) < 1e-4
    if "DmlExecutionProvider" in automatic.session.get_providers():
        def fail(*args, **kwargs):
            raise RuntimeError("simulated DirectML failure")

        monkeypatch.setattr(automatic.session, "run", fail)
        _, recovered = automatic.predict(image)
        assert np.array_equal(recovered, expected)
        assert automatic.fallback == "DirectML -> CPU: RuntimeError"
        assert automatic.session.get_providers() == ["CPUExecutionProvider"]
