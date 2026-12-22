import json
from pathlib import Path

import numpy as np
import pytest

from training.blemish_candidate import ARCHITECTURE, FILES, BlemishCandidate, acquire


def test_blemish_acquisition_preserves_modified_local_checkpoint(tmp_path):
    path = tmp_path / "joint_20210926.pth"
    path.write_bytes(b"my local checkpoint")
    with pytest.raises(ValueError, match="Changed local"):
        acquire(tmp_path)
    assert path.read_bytes() == b"my local checkpoint"


@pytest.mark.parametrize("field,value", [("ground_truth", True), ("production_enabled", True),
                                        ("intended_use", "automatic-heal")])
def test_blemish_loader_requires_unreviewed_proposal_contract(tmp_path, field, value):
    card = {"format_version": 1, "architecture": ARCHITECTURE, "ground_truth": False,
            "production_enabled": False, "intended_use": "annotation-proposal-only",
            "filename": "blemish-proposals.onnx", "source_checkpoint_sha256": FILES["joint_20210926.pth"][1]}
    card[field] = value
    (tmp_path / "model-card.json").write_text(json.dumps(card))
    with pytest.raises(ValueError, match="Unsupported"):
        BlemishCandidate(tmp_path)


def test_blemish_inference_rejects_bad_image_before_session_use():
    candidate = object.__new__(BlemishCandidate)
    for image in (np.zeros((4, 5, 3), np.float32), np.zeros((0, 5, 3), np.uint8),
                  np.zeros((4, 5), np.uint8), np.zeros((4, 5, 4), np.uint8)):
        with pytest.raises(ValueError, match="Expected RGB8"):
            candidate.predict(image)


@pytest.mark.models
def test_real_blemish_model_cpu_directml_agreement_and_fallback(monkeypatch):
    directory = Path(__file__).resolve().parents[1] / "runs/modelscope-blemish/onnx"
    if not (directory / "model-card.json").is_file():
        pytest.skip("Optional proposal model not exported")
    image = np.random.default_rng(16).integers(0, 256, (311, 219, 3), dtype=np.uint8)
    cpu = BlemishCandidate(directory, "cpu")
    expected = cpu.predict(image)
    automatic = BlemishCandidate(directory, "auto")
    actual = automatic.predict(image)
    assert actual.shape == image.shape[:2] and np.max(np.abs(actual - expected)) < 1e-4
    if "DmlExecutionProvider" in automatic.session.get_providers():
        def fail(*args, **kwargs):
            raise RuntimeError("simulated DirectML failure")

        monkeypatch.setattr(automatic.session, "run", fail)
        recovered = automatic.predict(image)
        assert np.array_equal(recovered, expected)
        assert automatic.fallback == "DirectML -> CPU: RuntimeError"
        assert automatic.session.get_providers() == ["CPUExecutionProvider"]
