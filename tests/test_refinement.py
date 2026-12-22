from threading import Event

import cv2
import numpy as np
import pytest
from types import SimpleNamespace

from beautystudio.engines import Cancelled, checkpoint
from beautystudio.refinement import SkinRefiner, choose_candidate, spread_points


def test_prompts_are_inside_the_region_and_empty_regions_produce_no_prompts():
    assert spread_points(np.zeros((40, 50), bool), 4).shape == (0, 2)
    binary = np.zeros((40, 50), bool)
    binary[7:31, 12:39] = True
    points = spread_points(binary, 4)
    assert points.shape == (4, 2)
    assert len(np.unique(points, axis=0)) == 4
    assert all(binary[int(y), int(x)] for x, y in points)
    assert np.array_equal(points, spread_points(binary, 4))


def test_candidate_rejects_background_expansion_even_with_high_predicted_iou():
    probability = np.zeros((64, 64), np.float32)
    probability[10:54, 15:49] = .95
    component = probability > .5
    logits = np.full((3, 256, 256), -10., np.float32)
    logits[0] = 10  # Whole image: high model score does not justify this.
    logits[1] = cv2.resize(component.astype(np.float32) * 20 - 10, (256, 256))
    selected, candidates = choose_candidate(logits, np.array([.99, .9, .8]), probability, component)
    assert selected == 1
    assert candidates[0]["background_fraction"] > .5 and not candidates[0]["eligible"]
    assert not candidates[2]["eligible"]
    assert choose_candidate(logits, np.array([.99, .1, .8]), probability, component)[0] is None


class BoundaryTestRefiner(SkinRefiner):
    def __init__(self):
        super().__init__(device="cpu")
        self.calls = 0

    def predict(self, rgb, points, labels, box):
        self.calls += 1
        logits = np.full((3, 256, 256), 10., np.float32)
        logits[:, 110:145, 110:145] = -10  # A texture-induced interior hole.
        return logits, np.ones(3, np.float32)


def test_refinement_can_only_change_boundary_band_not_interiors_or_distant_background(monkeypatch):
    monkeypatch.setattr("beautystudio.refinement.choose_candidate", lambda *args: (0, []))
    source = np.full((120, 140, 3), 128, np.uint8)
    probability = np.zeros((120, 140), np.float32)
    probability[30:90, 40:100] = 1
    original = (probability * 255).astype(np.uint8)
    engine = BoundaryTestRefiner()
    result, report = engine.refine(source, original, probability)
    assert engine.calls == 1 and report["refined_regions"] == 1
    assert np.all(result[40:80, 50:90] == 255)  # Reject interior holes.
    assert np.all(result[:25] == 0) and np.all(result[:, :35] == 0)
    assert np.any(result[28:30, 45:95] > 0)  # Boundary really can move.
    assert report["changed_pixels"] == np.count_nonzero(result != original)
    assert np.all(source == 128) and np.array_equal(original, (probability * 255).astype(np.uint8))


def test_refinement_skips_low_confidence_regions_without_inventing_prompts():
    source = np.zeros((80, 100, 3), np.uint8)
    probability = np.zeros((80, 100), np.float32)
    probability[20:40, 20:40] = .7
    mask = (probability * 255).astype(np.uint8)
    engine = BoundaryTestRefiner()
    result, report = engine.refine(source, mask, probability)
    assert engine.calls == 0 and report["skipped_regions"] == 1
    assert np.array_equal(result, mask)


def test_cancel_is_checked_before_model_inference():
    source = np.zeros((80, 100, 3), np.uint8)
    probability = np.zeros((80, 100), np.float32)
    probability[20:40, 20:40] = 1
    cancel = Event()
    cancel.set()
    engine = BoundaryTestRefiner()
    with pytest.raises(Cancelled):
        engine.refine(source, (probability * 255).astype(np.uint8), probability, lambda: checkpoint(cancel))
    assert engine.calls == 0


def test_gpu_inference_failure_retries_cpu_and_reports_it(monkeypatch):
    engine = SkinRefiner()
    def broken(*args):
        raise RuntimeError("simulated GPU failure")
    engine.encoder = SimpleNamespace(run=broken)
    engine.provider = "DmlExecutionProvider+CPUExecutionProvider"
    calls = []
    def sessions(cpu=False):
        calls.append(cpu)
        engine.encoder = SimpleNamespace(run=lambda *args: [np.zeros(1, np.float32)] * 3)
        engine.decoder = SimpleNamespace(run=lambda *args: [np.ones((1, 1, 3), np.float32),
            np.ones((1, 1, 3, 256, 256), np.float32), np.ones((1, 1, 1), np.float32)])
        engine.provider = "CPUExecutionProvider"
    monkeypatch.setattr(engine, "_sessions", sessions)
    logits, _ = engine.predict(np.zeros((40, 50, 3), np.uint8), np.array([[512, 512]]),
                               np.array([1]), np.array([0, 0, 1024, 1024]))
    assert calls == [True] and logits.shape == (3, 256, 256)
    assert "RuntimeError" in engine.fallback and engine.provider == "CPUExecutionProvider"


@pytest.mark.models
def test_real_sam2_segments_a_known_shape_and_cpu_matches_directml():
    image = np.full((240, 320, 3), [20, 40, 180], np.uint8)
    truth = np.zeros((240, 320), np.uint8)
    cv2.circle(truth, (160, 120), 70, 1, -1)
    image[truth > 0] = [230, 160, 50]
    points = np.array([[512, 512]], np.float32)
    labels = np.array([1], np.int64)
    box = np.array([80/320, 40/240, 240/320, 200/240], np.float32) * 1024
    cpu, auto = SkinRefiner(device="cpu"), SkinRefiner(device="auto")
    try:
        cpu_logits, cpu_scores = cpu.predict(image, points, labels, box)
        auto_logits, auto_scores = auto.predict(image, points, labels, box)
        assert np.max(np.abs(cpu_logits - auto_logits)) < .01
        assert np.max(np.abs(cpu_scores - auto_scores)) < .001
        index = int(cpu_scores.argmax())
        actual = cv2.resize(cpu_logits[index], (320, 240)) > 0
        intersection = np.count_nonzero(actual & (truth > 0))
        union = np.count_nonzero(actual | (truth > 0))
        assert intersection / union > .95
    finally:
        cpu.close()
        auto.close()
