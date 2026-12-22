from threading import Event

import numpy as np
import pytest

from beautystudio.engines import HealEngine, SkinEngine
from beautystudio.faces import FaceEngine
from beautystudio.model_store import MODEL_DIR, manifest, verify

pytestmark = pytest.mark.models


def test_real_face_model_reports_no_face_on_blank_image():
    engine = FaceEngine()
    try:
        result = engine.protect(np.full((128, 160, 3), 127, np.uint8))
        assert result.accepted == 0 and result.detected == 0
        assert not result.mask.any()
    finally:
        engine.close()


def test_pinned_weights_are_intact():
    for model in manifest():
        assert verify(model, MODEL_DIR).is_file()


def test_real_skin_model_returns_finite_probabilities():
    engine = SkinEngine()
    try:
        confidence = engine.predict(np.full((80, 120, 3), 128, dtype=np.uint8))
        assert confidence.shape == (80, 120)
        assert np.isfinite(confidence).all()
        assert 0 <= confidence.min() <= confidence.max() <= 1
    finally:
        engine.close()


def test_real_lama_restores_a_synthetic_defect_and_preserves_surroundings():
    source = np.full((160, 180, 3), [170, 140, 120], dtype=np.uint8)
    source[75:85, 85:95] = [200, 20, 40]
    mask = np.zeros(source.shape[:2], dtype=np.uint8)
    mask[72:88, 82:98] = 255
    engine = HealEngine(device="cpu")
    result = engine.predict(source, mask, Event(), lambda *args: None)
    assert np.array_equal(source[mask == 0], result[mask == 0])
    assert not np.array_equal(source[75:85, 85:95], result[75:85, 85:95])
    before_error = np.abs(source[75:85, 85:95].astype(float) - [170, 140, 120]).mean()
    after_error = np.abs(result[75:85, 85:95].astype(float) - [170, 140, 120]).mean()
    assert after_error < before_error


def test_gpu_conversion_failure_retries_original_cpu_model(monkeypatch):
    import onnxruntime as ort
    from beautystudio import gpu_model

    monkeypatch.setattr(ort, "get_available_providers", lambda: ["DmlExecutionProvider", "CPUExecutionProvider"])
    def fail_conversion(source):
        raise ValueError("simulated incompatible conversion")
    monkeypatch.setattr(gpu_model, "directml_model", fail_conversion)
    engine = HealEngine(device="auto")
    engine.runner = engine._create_session()
    assert engine.provider == "CPUExecutionProvider"
    assert "ValueError" in engine.fallback
    source = np.full((512, 512, 3), 127, np.uint8)
    mask = np.zeros((512, 512), np.uint8)
    mask[250:260, 250:260] = 255
    assert engine.predict_tile(source, mask).shape == source.shape
