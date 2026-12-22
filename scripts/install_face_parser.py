"""Install the optional, verified White Teeth ONNX bundle without PyTorch."""
import argparse
import json
import shutil
from pathlib import Path
from uuid import uuid4
from zipfile import ZipFile

from beautystudio.face_parser import FaceParser
from beautystudio.model_store import MODEL_DIR, digest

MODEL_HASH = "1cd79977c9e13b3940e749998515636551c71090fc5fa16c4d4bc8a9df8e553f"
FILES = {"easyportrait-fpn-1024.onnx": (113924084, MODEL_HASH),
         "EasyPortrait-en.pdf": (157632, "14f4845e9c8d3de875cbac4139491da368ab1040a7f565e02894477279134d22"),
         "EasyPortrait-ru.pdf": (198844, "dff3bd7a3341b59c711ece69d8a2ec48bef19db47e27831e6f86626f126780d5")}


def install(archive_path, destination=MODEL_DIR / "face_parser"):
    destination.parent.mkdir(parents=True, exist_ok=True)
    required = set(FILES) | {"model-card.json", "ATTRIBUTION.json"}
    staging = (destination.parent / ("face-parser-install-" + uuid4().hex)).resolve()
    if staging.parent != destination.parent.resolve():
        raise ValueError("Invalid installation staging path.")
    staging.mkdir()
    try:
        with ZipFile(archive_path) as archive:
            if set(archive.namelist()) != required or len(archive.namelist()) != len(required):
                raise ValueError("Unexpected or duplicate bundle members.")
            for name in sorted(required):
                info = archive.getinfo(name)
                limit = FILES[name][0] if name in FILES else 64 * 1024
                if info.file_size > limit or info.flag_bits & 1:
                    raise ValueError("Invalid bundle member size or encryption.")
                with archive.open(info) as source, (staging / name).open("wb") as target:
                    shutil.copyfileobj(source, target, 1024 * 1024)
                if name in FILES and ((staging / name).stat().st_size, digest(staging / name)) != FILES[name]:
                    raise ValueError(f"Bundle checksum mismatch: {name}")
        parser = FaceParser(staging, "cpu")
        parser.close()
        if destination.exists() and any(destination.iterdir()):
            if all((destination / name).is_file() and digest(destination / name) == digest(staging / name) for name in required):
                print("White Teeth model is already installed and verified.")
                return
            raise ValueError("Existing face_parser directory differs; preserve it and install to a new explicit destination.")
        destination.mkdir(parents=True, exist_ok=True)
        for name in sorted(required):
            shutil.copyfile(staging / name, destination / name)
    finally:
        # Only known files created by this invocation; no recursive removal.
        for name in required:
            (staging / name).unlink(missing_ok=True)
        staging.rmdir()
    print(json.dumps({"installed": str(destination), "model_sha256": MODEL_HASH,
                      "quality_status": "experimental; inspect the tooth mask before applying"}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--destination", type=Path, default=MODEL_DIR / "face_parser")
    args = parser.parse_args()
    install(args.archive, args.destination)
