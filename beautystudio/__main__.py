import argparse
import json
import shutil
import sys
from pathlib import Path
from threading import Event

from .engines import Engines
from .imaging import orient_cli_image
from .model_store import download_all
from .pipeline import RunOptions, run_pipeline
from .server import serve


def main():
    # Redirected Windows output may otherwise use cp1251, which cannot encode ×.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="BEAUTY STUDIO AI — local neural prototype")
    sub = parser.add_subparsers(dest="command", required=True)
    service = sub.add_parser("serve")
    service.add_argument("--device", choices=["auto", "cpu"], default="auto")
    sub.add_parser("download-models")
    process = sub.add_parser("process")
    process.add_argument("--input", type=Path, required=True)
    process.add_argument("--output", type=Path, required=True)
    process.add_argument("--module", choices=["skin_mask", "heal"], required=True)
    process.add_argument("--mask", type=Path)
    process.add_argument("--strength", type=float, default=0.7)
    process.add_argument("--region", choices=["face", "body", "both"], default="both")
    process.add_argument("--threshold", type=float, default=0.55)
    process.add_argument("--device", choices=["auto", "cpu"], default="auto")
    process.add_argument("--no-skin-gate", action="store_true")
    process.add_argument("--no-face-protection", action="store_true")
    process.add_argument("--feature-margin", type=float, default=0.015,
                         help="Protection margin as a fraction of detected face width, 0..0.05")
    args = parser.parse_args()
    if args.command == "serve":
        serve(args.device)
    elif args.command == "download-models":
        download_all()
    else:
        # Require a fresh result folder so neither the original nor prior work is overwritten.
        if args.output.exists() and any(args.output.iterdir()):
            parser.error("The output folder must be empty or new.")
        if args.module == "heal" and not args.mask:
            parser.error("Heal requires --mask (white = repair). Automatic detection is not available.")
        options = RunOptions(module=args.module, strength=args.strength, region=args.region,
                             threshold=args.threshold, skin_only=not args.no_skin_gate,
                             protect_features=not args.no_face_protection, feature_margin=args.feature_margin)
        args.output.mkdir(parents=True, exist_ok=True)
        orient_cli_image(args.input, args.output / "input.png")
        if args.mask:
            shutil.copyfile(args.mask, args.output / "selection.png")
        engines = Engines(device=args.device)
        try:
            report = run_pipeline(args.output, options, engines, Event(),
                                  lambda p, s: print(f"{p:.0%} {s}", flush=True))
            print(json.dumps(report, ensure_ascii=False, indent=2))
        finally:
            engines.close()


if __name__ == "__main__":
    main()
