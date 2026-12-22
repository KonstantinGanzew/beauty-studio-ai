import json
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch", reason="Optional training tools: run Setup-Training.ps1")

pytestmark = pytest.mark.training


def test_training_resume_export_and_holdout(tmp_path):
    from training.smoke import run
    report = run(tmp_path / "smoke")
    assert report["train_resume_export_evaluate"] == "passed"
    card = json.loads((tmp_path / "smoke/export/model-card.json").read_text())
    assert card["production_enabled"] is False
    assert card["data_audit"]["annotation_kinds"] == {"synthetic": 6}
    assert card["onnx_max_absolute_error"] < 1e-4
    checkpoint = torch.load(tmp_path / "smoke/run/last.pt", weights_only=True)
    assert checkpoint["epoch"] == 1 and len(checkpoint["history"]) == 2
    assert checkpoint["history"][-1]["training_loss"] < checkpoint["history"][0]["training_loss"]
    # Synthetic shapes must be learnable; this is deliberately not a portrait-quality gate.
    assert checkpoint["history"][-1]["validation"]["recall"] > 0.5
    from training.calibrate import calibrate
    from training.review import review
    folder = tmp_path / "smoke"
    policy = calibrate(SimpleNamespace(manifest=folder / "data/manifest.json", model_dir=folder / "export",
                                      output=folder / "policy.json", thresholds=[.3, .5, .7, .9, .99],
                                      min_precision=.5, max_protected_rate=.1))
    assert policy["selected_threshold"] is not None
    report = review(SimpleNamespace(manifest=folder / "data/manifest.json", model_dir=folder / "export",
                                    output=folder / "review", policy=folder / "policy.json", threshold=None,
                                    split="test", max_images=1))
    assert len(report["per_image"]) == 2 and report["visualized_images"] == 1
    assert report["production_enabled"] is False
    assert (folder / "review/case-00000/probability.png").is_file()
    assert not (folder / "review/case-00001").exists()


def test_protected_annotations_increase_false_positive_penalty():
    from training.train import segmentation_loss
    labels = torch.zeros(1, 3, 8, 8)
    labels[:, 2] = 1
    labels[:, 0, 0, 0] = 1
    labels[:, 1, 4, 4] = 1
    logits = torch.zeros(1, 1, 8, 8, requires_grad=True)
    segmentation_loss(logits, labels).backward()
    assert logits.grad[0, 0, 4, 4] > logits.grad[0, 0, 4, 5]
    assert logits.grad[0, 0, 0, 0] < 0  # Learning pushes the genuine defect towards positive.
