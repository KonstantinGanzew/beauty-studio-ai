from pathlib import Path
from threading import Event
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image
from pydantic import ValidationError

from beautystudio.engines import Cancelled, HealEngine
from beautystudio.faces import FaceProtection
from beautystudio.pipeline import RunOptions, run_pipeline


class TestHeal(HealEngine):
    __test__ = False

    def __init__(self):
        super().__init__(device="cpu")
        self.calls = 0
        self.provider = "test double"

    def predict_tile(self, image, mask):
        assert image.shape == (512, 512, 3)
        self.calls += 1
        return np.full_like(image, 200)


def fake_engines():
    def skin(rgb, region):
        confidence = np.zeros(rgb.shape[:2], dtype=np.float32)
        confidence[:, :rgb.shape[1] // 2] = 1
        return confidence
    def protect(rgb, margin, checkpoint=None):
        return FaceProtection(np.zeros(rgb.shape[:2], np.uint8), 0, 0, 0, False, [])
    return SimpleNamespace(skin=SimpleNamespace(predict=skin), heal=TestHeal(),
                           faces=SimpleNamespace(protect=protect), close=lambda: None)


def test_refined_skin_never_expands_heal_beyond_selection_or_into_protected_features(tmp_path):
    fixture(tmp_path)
    engines = fake_engines()
    protected = np.zeros((100, 100), np.uint8)
    protected[22:25, 47:52] = 255
    engines.faces.protect = lambda *args: FaceProtection(protected, 1, 1, 0, False, [])
    engines.refiner = SimpleNamespace(refine=lambda rgb, mask, probability, *args: (
        np.full_like(mask, 255), {"enabled": True, "refined_regions": 1,
                                 "skipped_regions": 0, "fallback": None}))
    report = run_pipeline(tmp_path, RunOptions(module="heal", refine_skin=True, strength=1, feather=0),
                          engines, Event(), lambda *args: None)
    actual = np.array(Image.open(tmp_path / "result.png"))
    selection = np.array(Image.open(tmp_path / "selection.png"))
    assert np.all(actual[selection == 0] == 50)
    assert np.all(actual[protected > 0] == 50)
    assert report["masked_pixels"] == 85
    assert report["skin_refinement"]["enabled"]


def fixture(directory: Path, size=(100, 100)):
    Image.new("RGB", size, (50, 50, 50)).save(directory / "input.png")
    mask = np.zeros(size[::-1], dtype=np.uint8)
    mask[20:30, 45:55] = 255
    Image.fromarray(mask).save(directory / "selection.png")


def test_full_pipeline_applies_skin_gate_and_strength_once(tmp_path):
    fixture(tmp_path)
    engines = fake_engines()
    report = run_pipeline(tmp_path, RunOptions(module="heal", strength=.5, feather=0),
                          engines, Event(), lambda *args: None)
    result = np.array(Image.open(tmp_path / "result.png"))
    assert np.all(result[20:30, 45:50] == 125)
    assert np.all(result[20:30, 50:55] == 50)
    assert report["outside_mask_max_error"] == 0
    assert report["masked_pixels"] == 50
    assert engines.heal.calls > 0
    assert (tmp_path / "report.json").is_file()


def test_native_tiling_covers_seams_and_boundaries_without_touching_other_pixels():
    image = np.full((721, 1203, 3), 50, dtype=np.uint8)
    mask = np.zeros(image.shape[:2], dtype=np.uint8)
    mask[0:10, 0:10] = 255
    mask[380:400, 380:400] = 255
    mask[-10:, -10:] = 255
    result = TestHeal().predict(image, mask, Event(), lambda *args: None)
    assert np.all(result[mask > 0] == 200)
    assert np.array_equal(result[mask == 0], image[mask == 0])


def test_cancellation_prevents_inference_and_result(tmp_path):
    fixture(tmp_path)
    cancel = Event()
    cancel.set()
    engines = fake_engines()
    with pytest.raises(Cancelled):
        run_pipeline(tmp_path, RunOptions(module="heal"), engines, cancel, lambda *args: None)
    assert engines.heal.calls == 0
    assert not (tmp_path / "effect.png").exists()


@pytest.mark.parametrize("problem", ["missing", "empty", "large"])
def test_invalid_selection_rejected_before_neural_inference(tmp_path, problem):
    fixture(tmp_path)
    if problem == "missing":
        (tmp_path / "selection.png").unlink()
    else:
        Image.new("L", (100, 100), 0 if problem == "empty" else 255).save(tmp_path / "selection.png")
    engines = fake_engines()
    with pytest.raises(ValueError):
        run_pipeline(tmp_path, RunOptions(module="heal"), engines, Event(), lambda *args: None)
    assert engines.heal.calls == 0


@pytest.mark.parametrize("values", [dict(module="skin_tone"), dict(module="heal", strength=2),
                                  dict(module="heal", strength=float("nan")),
                                  dict(module="heal", auto_detect=True)])
def test_unsupported_or_invalid_requests_do_not_silently_run_filters(values):
    with pytest.raises(ValidationError):
        RunOptions(**values)


@pytest.mark.parametrize("skin_only", [True, False])
def test_face_features_stay_exactly_original_independently_of_skin_gate(tmp_path, skin_only):
    fixture(tmp_path)
    engines = fake_engines()
    protected = np.zeros((100, 100), np.uint8)
    protected[22:28, 46:49] = 255
    engines.faces.protect = lambda *_: FaceProtection(protected, 1, 1, 0, False, [])
    report = run_pipeline(tmp_path, RunOptions(module="heal", strength=1, skin_only=skin_only,
                                              feather=4), engines, Event(), lambda *args: None)
    result = np.array(Image.open(tmp_path / "result.png"))
    mask = np.array(Image.open(tmp_path / "mask.png"))
    effect = np.array(Image.open(tmp_path / "effect.png"))
    assert np.all(mask[protected > 0] == 0)
    assert np.all(result[protected > 0] == 50)
    assert np.all(effect[protected > 0] == 50)
    assert report["protected_max_error"] == 0
    assert report["excluded_by_protection"] == 18
    assert report["face_analysis"]["accepted"] == 1
    assert np.any(result[mask > 0] != 50)


def test_entirely_protected_selection_does_not_run_heal(tmp_path):
    fixture(tmp_path)
    engines = fake_engines()
    engines.faces.protect = lambda *_: FaceProtection(np.full((100, 100), 255, np.uint8), 1, 1, 0, False, [])
    with pytest.raises(ValueError, match="защищённые зоны"):
        run_pipeline(tmp_path, RunOptions(module="heal"), engines, Event(), lambda *args: None)
    assert engines.heal.calls == 0


def test_disabling_protection_skips_face_inference_and_records_the_choice(tmp_path):
    fixture(tmp_path)
    engines = fake_engines()
    def unexpected(*_):
        pytest.fail("Face model called after protection was disabled")
    engines.faces.protect = unexpected
    report = run_pipeline(tmp_path, RunOptions(module="heal", protect_features=False), engines,
                          Event(), lambda *args: None)
    assert report["face_analysis"]["enabled"] is False
    assert report["protected_pixels"] == 0
    assert any("отключена" in text for text in report["warnings"])


def test_no_face_is_an_explicit_warning_not_a_claim_of_protection(tmp_path):
    fixture(tmp_path)
    report = run_pipeline(tmp_path, RunOptions(module="skin_mask"), fake_engines(), Event(), lambda *args: None)
    assert report["face_analysis"]["accepted"] == 0
    assert report["protected_pixels"] == 0
    assert any("Лица не найдены" in text for text in report["warnings"])
