"""Synthetic per-effect pairs and an actual train/resume/export/holdout engineering check."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image

from beautystudio.photometric import CHANNELS, render_u8

from .data import SPLITS
from .paired import evaluate, export, train


def create_pairs(output, module):
    if module not in ("skin_tone", "dodge_burn"):
        raise ValueError("Use training.mattifier_fixtures for the Mattifier task.")
    if output.exists() and any(output.iterdir()):
        raise ValueError("Synthetic fixture folder must be empty.")
    output.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)
    rows = []
    for index in range(6):
        # Noise and a one-pixel checker pattern make lost source detail detectable.
        yy, xx = np.mgrid[:64, :64]
        texture = (rng.normal(0, 2, (64, 64)) + ((xx + yy) % 2 - .5) * 5)[..., None]
        target = np.round(np.clip(np.array([175, 132, 112]) + texture, 0, 255)).astype(np.uint8)
        protected = np.zeros((64, 64), dtype=bool)
        protected[26:34, 28:36] = True
        target[protected] = [62, 42, 30]
        editable = np.zeros_like(protected)
        editable[4:60, 4:60] = True
        editable &= ~protected
        correction = index % 2 == 0
        fields = np.zeros((64, 64, CHANNELS[module]), dtype=np.float32)
        if correction:
            bump = np.maximum(0, 1 - ((xx - 30) / 22) ** 2 - ((yy - 28) / 21) ** 2)
            fields[:] = bump[..., None] * ([.35] if module == "dodge_burn" else [.13, -.11])
        source = render_u8(target, fields, module, editable, protected)
        for name, image in (("source", source), ("target", target),
                            ("editable", editable.astype(np.uint8) * 255),
                            ("protected", protected.astype(np.uint8) * 255)):
            Image.fromarray(image).save(output / f"{index}-{name}.png")
        rows.append({"id": f"synthetic-{index}", "image": f"{index}-source.png", "target": f"{index}-target.png",
                     "editable_mask": f"{index}-editable.png", "protected_mask": f"{index}-protected.png",
                     "subject_id": f"generated-{index}", "session_id": f"generated-scene-{index}",
                     "split": SPLITS[index // 2], "annotation_kind": "synthetic",
                     "pair_kind": "correction" if correction else "identity"})
    manifest = {"format_version": 1, "task": module,
                "dataset": {"id": f"synthetic-{module}-engineering-fixture", "source": "training/paired_smoke.py",
                            "license": "MIT (generated fixture)", "use_scope": "commercial-allowed",
                            "rights_note": "Generated texture and known corrections; no photographs or beauty-quality claim.",
                            "subject_groups_reviewed": True, "alignment_reviewed": True, "effect_isolation_reviewed": True},
                "samples": rows}
    path = output / "manifest.json"
    path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return path


def run(output, module, device="cpu"):
    if output.exists() and any(output.iterdir()):
        raise ValueError("Use a new empty smoke output folder.")
    manifest = create_pairs(output / "data", module)
    args = SimpleNamespace(manifest=manifest, output=output / "run", device=device,
                           epochs=12, steps=64, batch_size=4, tile=64, threads=2, seed=42,
                           lr=.003, smoothness=.02, limit=None, resume=None)
    train(args)
    args.resume, args.epochs = output / "run/last.pt", 24
    best = train(args)
    card = export(SimpleNamespace(checkpoint=best, output=output / "export"))
    metrics = evaluate(SimpleNamespace(manifest=manifest, model_dir=output / "export", split="test",
                                       output=output / "test", max_images=2, device="cpu"))
    if metrics["target_error_after"] >= .75 * metrics["target_error_before"]:
        raise ValueError("The CNN failed the synthetic learning check: at least 25% task-error reduction required.")
    report = {"task": module, "device": card["training_device"], "device_name": card["training_device_name"],
              "train_resume_export_test": "passed", "target_error_before": metrics["target_error_before"],
              "target_error_after": metrics["target_error_after"], "onnx_max_absolute_error": card["onnx_max_absolute_error"],
              "outside_max_rgb_error": metrics["outside_max_rgb_error"],
              "protected_max_rgb_error": metrics["protected_max_rgb_error"],
              "professional_quality_evaluated": False, "production_enabled": False,
              "purpose": "synthetic photometric engineering test, not skin-retouching quality"}
    (output / "smoke-report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--module", choices=["skin_tone", "dodge_burn"], required=True)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.output, args.module, args.device)
