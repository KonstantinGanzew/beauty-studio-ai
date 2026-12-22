import argparse
import json
import sys
from pathlib import Path


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="BEAUTY STUDIO AI: offline model development")
    commands = parser.add_subparsers(dest="command", required=True)
    validate = commands.add_parser("validate", help="Validate data, masks and train/validation/test groups")
    validate.add_argument("manifest", type=Path)
    validate.add_argument("--output", type=Path)
    train = commands.add_parser("train-defects", help="Train a research defect-segmentation candidate")
    train.add_argument("manifest", type=Path)
    train.add_argument("--output", type=Path, required=True)
    train.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    train.add_argument("--epochs", type=int, default=30)
    train.add_argument("--steps", type=int, default=128)
    train.add_argument("--batch-size", type=int, default=4)
    train.add_argument("--tile", type=int, default=256)
    train.add_argument("--threads", type=int, default=4)
    train.add_argument("--seed", type=int, default=42)
    train.add_argument("--lr", type=float, default=0.0003)
    train.add_argument("--positive-weight", type=float, default=4)
    train.add_argument("--protected-weight", type=float, default=4)
    train.add_argument("--resume", type=Path)
    export = commands.add_parser("export", help="Export ONNX and verify numerical equivalence")
    export.add_argument("checkpoint", type=Path)
    export.add_argument("--output", type=Path, required=True)
    evaluate = commands.add_parser("evaluate", help="Evaluate exported ONNX on all pixels of a held-out split")
    evaluate.add_argument("manifest", type=Path)
    evaluate.add_argument("--model-dir", type=Path, required=True)
    evaluate.add_argument("--split", choices=["validation", "test"], default="test")
    evaluate.add_argument("--threshold", type=float, default=0.5)
    evaluate.add_argument("--output", type=Path, required=True)
    importer = commands.add_parser("import-coco", help="Import local COCO polygon masks with reviewed groups")
    importer.add_argument("coco", type=Path)
    importer.add_argument("--images", type=Path, required=True)
    importer.add_argument("--groups", type=Path, required=True)
    importer.add_argument("--provenance", type=Path, required=True)
    importer.add_argument("--output", type=Path, required=True)
    importer.add_argument("--defect-classes", nargs="+", default=["acne"])
    importer.add_argument("--protected-classes", nargs="+", default=["freckles", "nevus"])
    calibration = commands.add_parser("calibrate", help="Select a threshold on validation only")
    calibration.add_argument("manifest", type=Path)
    calibration.add_argument("--model-dir", type=Path, required=True)
    calibration.add_argument("--output", type=Path, required=True)
    calibration.add_argument("--thresholds", nargs="+", type=float,
                             default=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99])
    calibration.add_argument("--min-precision", type=float, default=0.98)
    calibration.add_argument("--max-protected-rate", type=float, default=0.0)
    inspection = commands.add_parser("review", help="Create an offline visual prediction/error report")
    inspection.add_argument("manifest", type=Path)
    inspection.add_argument("--model-dir", type=Path, required=True)
    inspection.add_argument("--split", choices=["validation", "test"], default="validation")
    inspection.add_argument("--output", type=Path, required=True)
    inspection.add_argument("--max-images", type=int, default=12)
    choice = inspection.add_mutually_exclusive_group(required=True)
    choice.add_argument("--threshold", type=float)
    choice.add_argument("--policy", type=Path)
    args = parser.parse_args()
    if args.command == "validate":
        from .data import validate_manifest
        _, report = validate_manifest(args.manifest)
        rendered = json.dumps(report, indent=2, ensure_ascii=False)
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(rendered, encoding="utf-8")
        print(rendered)
    elif args.command == "train-defects":
        from .train import train
        train(args)
    elif args.command == "export":
        from .export import export
        export(args)
    elif args.command == "evaluate":
        if not 0 < args.threshold < 1:
            parser.error("--threshold must be between 0 and 1")
        from .export import evaluate_export
        evaluate_export(args)
    elif args.command == "import-coco":
        from .import_coco import import_coco
        import_coco(args)
    elif args.command == "calibrate":
        from .calibrate import calibrate
        calibrate(args)
    elif args.command == "review":
        from .review import review
        review(args)


if __name__ == "__main__":
    main()
