import json
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from training.calibrate import load_policy, select_threshold, validation_curve
from training.fixtures import create_fixture
from training.metrics import evaluate, prediction_tiles
from training.review import overlays, write_html


def test_native_tiles_count_border_pixels_once_and_reject_invalid_prediction():
    image = np.full((65, 71, 3), 128, dtype=np.uint8)
    coverage = np.zeros(image.shape[:2], dtype=np.uint8)
    for area, probability in prediction_tiles(image, lambda x: x[:, :1], 32):
        coverage[area] += 1
        assert np.allclose(probability, 128 / 255)
    assert (coverage == 1).all()
    for invalid in (np.nan, np.inf, -0.1, 1.1):
        with pytest.raises(ValueError, match="probability|probabilities"):
            list(prediction_tiles(image, lambda x: np.full((1, 1, 32, 32), invalid), 32))


def test_threshold_selection_preserves_protection_constraint_and_rejects_all_negative():
    curve = [
        {"threshold": .4, "tp": 12, "precision": .99, "recall": .9,
         "worst_image_protected_false_positive_rate": .1},
        {"threshold": .7, "tp": 8, "precision": .98, "recall": .6,
         "worst_image_protected_false_positive_rate": 0},
        {"threshold": .99, "tp": 0, "precision": 1, "recall": 0,
         "worst_image_protected_false_positive_rate": 0}]
    assert select_threshold(curve, .98, 0) == .7
    assert select_threshold(curve, .999, 0) is None
    assert select_threshold(curve, .98, .1) == .4


def test_calibration_does_not_read_training_or_test_images(tmp_path):
    manifest = create_fixture(tmp_path / "data")
    data = json.loads(manifest.read_text())
    # Files excluded from threshold fitting are deliberately unavailable.
    for row in data["samples"]:
        if row["split"] != "validation":
            (manifest.parent / row["image"]).unlink()
    def predict(image):
        return np.full((1, 1, 32, 32), .6, dtype=np.float32)
    curve, rows = validation_curve(predict, data, manifest.parent, 32, [.5, .7])
    assert len(rows) == 2
    assert curve[0]["recall"] == 1 and curve[1]["recall"] == 0
    assert curve[0]["protected_false_positive_rate"] == 1
    evaluated = evaluate(predict, data, manifest.parent, "validation", 32, .5)
    assert evaluated["pixel_aggregate"]["tp"] == curve[0]["tp"]


def test_policy_rejects_different_model_dataset_or_test_tuning(tmp_path):
    candidate = SimpleNamespace(card={"sha256": "expected-model"}, tile=64)
    audit = {"fingerprint": "expected-data"}
    row = {"threshold": .8, "tp": 8, "precision": .99, "recall": .6,
           "worst_image_protected_false_positive_rate": 0}
    policy = {"format_version": 1, "split": "validation", "model_sha256": "expected-model",
              "dataset_fingerprint": "expected-data", "tile_size": 64, "production_enabled": False,
              "purpose": "threshold-selection-on-validation-only", "status": "candidate-threshold-found",
              "selected_threshold": .8, "curve": [row],
              "constraints": {"minimum_precision": .98,
                              "maximum_per_image_protected_false_positive_rate": 0}}
    path = tmp_path / "policy.json"
    path.write_text(json.dumps(policy))
    assert load_policy(path, candidate, audit)[0] == .8
    for change in ({"model_sha256": "another"}, {"dataset_fingerprint": "another"},
                   {"split": "test"}, {"selected_threshold": None}, {"selected_threshold": .5}):
        path.write_text(json.dumps({**policy, **change}))
        with pytest.raises(ValueError):
            load_policy(path, candidate, audit)


def test_visual_overlays_and_html_escape_untrusted_sample_ids(tmp_path):
    target = np.array([[True, True], [False, False]])
    protected = np.array([[False, False], [True, False]])
    prediction = np.array([[True, False], [True, True]])
    predicted, labels, errors = overlays(prediction, target, protected)
    assert tuple(errors[0, 0]) == (0, 0, 0, 0)  # Correct prediction remains transparent.
    assert tuple(errors[0, 1]) == (255, 195, 40, 210)  # Missed defect.
    assert tuple(errors[1, 0]) == (220, 80, 255, 230)  # Protected false positive.
    assert tuple(errors[1, 1]) == (255, 70, 80, 210)  # Other false positive.
    assert labels[1, 0, 3] and predicted[1, 0, 3]
    report = {"split": "test", "threshold": .5, "visualized_images": 1,
              "pixel_aggregate": {"precision": 1/3, "recall": .5, "dice_f1": .4,
                                  "protected_false_positive_pixels": 1, "protected_pixels": 1},
              "per_image": [{"id": '<script src="https://example.invalid/x"></script>', "assets": "case-00000",
                             "width": 2, "precision": 1/3, "recall": .5,
                             "protected_false_positive_pixels": 1}]}
    path = tmp_path / "review.html"
    write_html(path, report)
    content = path.read_text(encoding="utf-8")
    assert '<script src="https:' not in content
    assert "&lt;script" in content and "default-src 'none'" in content
    destination = tmp_path / "errors.png"
    Image.fromarray(errors).save(destination)
    assert np.array_equal(np.array(Image.open(destination)), errors)
