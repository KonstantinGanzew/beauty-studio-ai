"""Reproducible synthetic Mattifier learning/ONNX/CPU/DirectML experiment."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

from .mattifier_fixtures import create_pairs
from .paired import evaluate, export, train


def run(output, device="cpu", epochs=24, steps=64):
    if output.exists() and any(output.iterdir()):
        raise ValueError("Experiment output must be new or empty.")
    if epochs < 2 or steps < 1:
        raise ValueError("At least two epochs and one step are required.")
    manifest = create_pairs(output / "data")
    args = SimpleNamespace(manifest=manifest, output=output / "run", device=device,
                           epochs=epochs // 2, steps=steps, batch_size=8, tile=128, threads=2,
                           seed=42, lr=.001, smoothness=.005, limit=None, resume=None)
    train(args)
    args.resume, args.epochs = output / "run/last.pt", epochs
    best = train(args)
    card = export(SimpleNamespace(checkpoint=best, output=output / "export"))
    reports = {}
    for inference_device in ("cpu", "auto"):
        reports[inference_device] = evaluate(SimpleNamespace(
            manifest=manifest, model_dir=output / "export", split="test",
            output=output / f"test-{inference_device}", max_images=12, device=inference_device))
    metrics = reports["cpu"]
    improvement = 1 - metrics["target_error_after"] / metrics["target_error_before"]
    report = {"task": "mattifier", "training_device": card["training_device"],
              "training_device_name": card["training_device_name"],
              "onnx_max_absolute_error": card["onnx_max_absolute_error"],
              "test_linear_rgb_error_before": metrics["target_error_before"],
              "test_linear_rgb_error_after": metrics["target_error_after"],
              "test_error_reduction_fraction": improvement,
              "worst_identity_mean_rgb_change": metrics["worst_identity_mean_rgb_change"],
              "outside_max_rgb_error": metrics["outside_max_rgb_error"],
              "protected_max_rgb_error": metrics["protected_max_rgb_error"],
              "saturated_max_rgb_error": max(row["saturated_max_rgb_error"] for row in metrics["per_image"]),
              "inference_providers": {key: value["providers"] for key, value in reports.items()},
              "engineering_learning_check": improvement >= .25,
              "engineering_identity_check": metrics["worst_identity_mean_rgb_change"] <= 1,
              "professional_quality_evaluated": False, "production_enabled": False,
              "purpose": "synthetic curved dielectric patches; not evidence of skin/portrait quality"}
    (output / "smoke-report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--epochs", type=int, default=24)
    parser.add_argument("--steps", type=int, default=64)
    args = parser.parse_args()
    run(args.output, args.device, args.epochs, args.steps)
