"""Recompute sparse metrics, run CPU inference, and compare the fixed control."""
import json
import time

import numpy as np
from PIL import Image, ImageDraw
import torch

from beautystudio.model_store import ROOT, digest
from training.blemish_candidate import load_detector
from training.partial_skin import load
from training.skin_transfer import DecoderTail, normalized
from training.train_partial_skin import metrics, pilot_gates

RUN = ROOT / "runs/scin-input-augmentation-v1"
OUTPUT = ROOT / ".artifacts/scin-input-augmentation-review-v1"


def overlay(rgb, selected, color):
    result = rgb.copy()
    result[selected] = np.rint(.55 * rgb[selected] + .45 * np.array(color)).astype(np.uint8)
    return result


def main():
    report = json.loads((RUN / "report.json").read_text(encoding="utf-8"))
    control_path = ROOT / report["plan"]["control_report"]
    control = json.loads(control_path.read_text(encoding="utf-8"))
    manifest_path = ROOT / report["plan"]["manifest"]
    _, samples = load(manifest_path, allow_drafts=True)
    for folder, body in ((RUN, report), (control_path.parent, control)):
        for name, checksum in body["files_sha256"].items():
            if digest(folder / name) != checksum:
                raise ValueError("Saved experiment file changed: " + name)
    if report["backbone_before_sha256"] != report["backbone_after_sha256"]:
        raise ValueError("Frozen backbone changed.")
    records = report["transformed_records"]
    assert len(records) == 88
    assert len([row for row in records if row["split"] == "validation"]) == 3
    assert all(row["view"] == "identity" for row in records if row["split"] == "validation")
    OUTPUT.mkdir(exist_ok=False)
    torch.set_num_threads(4)
    model = load_detector(ROOT / report["plan"]["model_source"]).eval()
    checkpoint = torch.load(RUN / "selected-tail.pt", map_location="cpu", weights_only=True)
    assert checkpoint["plan_sha256"] == report["plan_sha256"]
    tail = DecoderTail(model)
    tail.load_state_dict(checkpoint["tail"], strict=True)
    tail.install(model)
    rows = []
    with torch.inference_mode():
        for row, rgb, labels in samples:
            for folder, body in ((RUN, report), (control_path.parent, control)):
                observed = next(item for item in body["rows"] if item["id"] == row["id"])
                for kind in ("baseline", "selected"):
                    scores = np.load(folder / (row["id"] + "-" + kind + ".npy"), allow_pickle=False)
                    assert metrics(scores, labels) == observed[kind]
            if row["split"] != "validation":
                continue
            start = time.monotonic()
            probability = model(normalized(rgb, "cpu")).sigmoid().squeeze().numpy()
            elapsed = time.monotonic() - start
            selected = np.load(RUN / (row["id"] + "-selected.npy"), allow_pickle=False)
            base = np.load(RUN / (row["id"] + "-baseline.npy"), allow_pickle=False)
            original_control = np.load(control_path.parent / (row["id"] + "-selected.npy"), allow_pickle=False)
            assert np.isfinite(probability).all()
            destination = OUTPUT / (row["id"] + "-cpu.npy")
            np.save(destination, probability)
            draft = overlay(rgb, labels == 0, [0, 240, 220])
            draft = overlay(draft, labels == 1, [255, 65, 75])
            panels = {"Original": rgb, "Draft: candidate / retain": draft,
                      "Pretrained": overlay(rgb, base >= .5, [255, 65, 75]),
                      "Control, step 400": overlay(rgb, original_control >= .5, [255, 65, 75]),
                      "Augmented, step 500": overlay(rgb, selected >= .5, [255, 65, 75])}
            canvas = Image.new("RGB", (384 * len(panels), 420), "#20252b")
            draw = ImageDraw.Draw(canvas)
            for index, (title, pixels) in enumerate(panels.items()):
                draw.text((384 * index + 10, 10), title, fill="white")
                canvas.paste(Image.fromarray(pixels), (384 * index, 36))
            comparison = OUTPUT / (row["id"] + "-comparison.png")
            canvas.save(comparison)
            difference = np.abs(probability - selected)
            rows.append({"id": row["id"], "cpu_seconds": elapsed,
                         "cpu_max_probability_difference": float(difference.max()),
                         "cpu_mean_probability_difference": float(difference.mean()),
                         "cpu_threshold_disagreements": int(np.sum((probability >= .5) != (selected >= .5))),
                         "cpu_metrics": metrics(probability, labels), "selected_metrics": metrics(selected, labels),
                         "control_metrics": metrics(original_control, labels),
                         "cpu_probability_sha256": digest(destination), "comparison": comparison.name,
                         "comparison_sha256": digest(comparison)})
    actual = {"candidate_recall": sum(row["selected_metrics"]["true_positive"] for row in rows) / sum(row["selected_metrics"]["candidate_pixels"] for row in rows),
              "retained_false_positive_rate": sum(row["selected_metrics"]["false_positive"] for row in rows) / sum(row["selected_metrics"]["retained_pixels"] for row in rows)}
    assert actual == report["actual_validation"]
    gates = pilot_gates(report["history"][0]["validation"], actual, [row["selected_metrics"] for row in rows], report["plan"]["gates"])
    assert gates == report["pilot_gates"]
    result = {"completed": True, "source_report_sha256": digest(RUN / "report.json"),
              "control_report_sha256": digest(control_path), "manifest_sha256": digest(manifest_path),
              "control": control["actual_validation"], "augmented": actual, "selected_step": report["selected_step"],
              "control_selected_step": control["selected_step"], "rows": rows, "pilot_gates": gates,
              "all_twenty_crop_metrics_recomputed": True, "validation_augmentation_count": 0,
              "cpu_executed_validation_crops": 3, "numeric_equivalence_tolerance_predeclared": False,
              "expert_verified": False, "independent_test": False, "production_enabled": False,
              "code_sha256": digest(ROOT / "scripts/review_skin_augmentation.py")}
    with (ROOT / "docs/results/scin-input-augmentation-v1.json").open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2)
    print(json.dumps({"completed": True, "control": result["control"], "augmented": actual,
                      "pilot_gates": gates, "cpu_crops": 3}), flush=True)


if __name__ == "__main__":
    main()
