"""Run the actual train/resume/export/evaluation pipeline on a tiny synthetic fixture."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import torch

from .export import evaluate_export, export
from .fixtures import create_fixture
from .train import train


def run(output, device="cpu"):
    if output.exists() and any(output.iterdir()):
        raise ValueError("Use a new empty smoke-test output directory.")
    manifest = create_fixture(output / "data")
    arguments = SimpleNamespace(manifest=manifest, output=output / "run", device=device,
                                epochs=1, steps=12, batch_size=2, tile=64, threads=2, seed=42,
                                lr=0.001, positive_weight=4, protected_weight=4, resume=None)
    train(arguments)
    arguments.resume = output / "run" / "last.pt"
    arguments.epochs = 2
    best = train(arguments)
    export(SimpleNamespace(checkpoint=best, output=output / "export"))
    evaluate_export(SimpleNamespace(manifest=manifest, model_dir=output / "export", split="test",
                                    threshold=0.5, output=output / "test-report.json"))
    report = {"purpose": "synthetic engineering test only", "train_resume_export_evaluate": "passed",
              "training_device": device,
              "device_name": torch.cuda.get_device_name() if device == "cuda" else "CPU",
              "torch_version": str(torch.__version__),
              "professional_quality_evaluated": False, "production_model_installed": False}
    (output / "smoke-report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = parser.parse_args()
    print(json.dumps(run(args.output, args.device)))
