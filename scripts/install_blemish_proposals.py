"""Install the optional, pinned neural proposal bundle without PyTorch."""
import argparse
import json
import shutil
from pathlib import Path
from uuid import uuid4
from zipfile import ZipFile

from beautystudio.blemish_proposals import BlemishCandidate, MODEL_BYTES, MODEL_FILENAME, MODEL_SHA256
from beautystudio.model_store import MODEL_DIR, digest

FILES = {
    MODEL_FILENAME: (MODEL_BYTES, MODEL_SHA256),
    "Apache-2.0.txt": (11358, "cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30"),
    "upstream-model-card.md": (5017, "c48fae6c29d05c065867b830b7393d6e60a32fae875726b7e8d2c4e7258512b9"),
}
REQUIRED = set(FILES) | {"model-card.json", "ATTRIBUTION.json"}


def install(archive_path, destination=MODEL_DIR / "blemish_proposals"):
    destination = destination.resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    staging = (destination.parent / ("proposal-install-" + uuid4().hex)).resolve()
    if staging.parent != destination.parent or staging == destination:
        raise ValueError("Invalid installation staging path.")
    staging.mkdir()
    try:
        with ZipFile(archive_path) as archive:
            if set(archive.namelist()) != REQUIRED or len(archive.namelist()) != len(REQUIRED):
                raise ValueError("Unexpected or duplicate bundle members.")
            for name in sorted(REQUIRED):
                info = archive.getinfo(name)
                limit = FILES[name][0] if name in FILES else 64 * 1024
                if info.file_size > limit or info.flag_bits & 1:
                    raise ValueError("Invalid bundle member size or encryption.")
                with archive.open(info) as source, (staging / name).open("wb") as target:
                    shutil.copyfileobj(source, target, 1024 * 1024)
                if name in FILES and ((staging / name).stat().st_size, digest(staging / name)) != FILES[name]:
                    raise ValueError(f"Proposal bundle checksum mismatch: {name}")
        attribution = json.loads((staging / "ATTRIBUTION.json").read_text(encoding="utf-8"))
        if attribution.get("purpose") != "editable-region-proposals-only" or attribution.get("review_required") is not True:
            raise ValueError("Proposal attribution must declare mandatory review.")
        candidate = BlemishCandidate(staging, "cpu")
        candidate.session = None
        if destination.exists():
            if not destination.is_dir():
                raise ValueError("Proposal destination is not a directory.")
            if any(destination.iterdir()):
                if all((destination / name).is_file() and digest(destination / name) == digest(staging / name)
                       for name in REQUIRED):
                    print("Proposal model is already installed and verified.")
                    return
                raise ValueError("Existing proposal directory differs; preserve it and use a new explicit destination.")
            destination.rmdir()  # Checked, explicit empty destination only; never recursive.
        staging.replace(destination)  # Atomic rename within the verified common parent.
    finally:
        if staging.is_dir():
            for name in REQUIRED:
                (staging / name).unlink(missing_ok=True)
            staging.rmdir()
    print(json.dumps({"installed": str(destination), "model_sha256": MODEL_SHA256,
                      "purpose": "editable proposals; no automatic removal", "review_required": True}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--destination", type=Path, default=MODEL_DIR / "blemish_proposals")
    args = parser.parse_args()
    install(args.archive, args.destination)
