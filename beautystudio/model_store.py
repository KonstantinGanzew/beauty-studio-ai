"""Pinned downloads. Inference never downloads or executes remote model code."""

import hashlib
import json
from pathlib import Path
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "models"


def manifest() -> list[dict]:
    return json.loads((MODEL_DIR / "manifest.json").read_text(encoding="utf-8"))["models"]


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify(entry: dict, directory: Path = MODEL_DIR) -> Path:
    path = directory / entry["filename"]
    if not path.is_file():
        raise FileNotFoundError(f"Нет модели {entry['filename']}. Запустите Setup.ps1.")
    if path.stat().st_size != entry["bytes"] or digest(path) != entry["sha256"]:
        raise ValueError(f"Контрольная сумма модели {entry['filename']} не совпадает.")
    return path


def model_path(model_id: str, directory: Path = MODEL_DIR) -> Path:
    return verify(next(item for item in manifest() if item["id"] == model_id), directory)


def download_all() -> None:
    for entry in manifest():
        try:
            verify(entry)
            print(f"Verified: {entry['filename']}", flush=True)
            continue
        except (FileNotFoundError, ValueError):
            pass
        destination = MODEL_DIR / entry["filename"]
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_suffix(destination.suffix + ".part")
        print(f"Downloading {entry['filename']} ({entry['bytes'] // 1024**2} MiB)", flush=True)
        request = Request(entry["url"], headers={"User-Agent": "BeautyStudioAI/0.1"})
        try:
            with urlopen(request, timeout=60) as response, temporary.open("wb") as stream:
                while chunk := response.read(1024 * 1024):
                    stream.write(chunk)
            if temporary.stat().st_size != entry["bytes"] or digest(temporary) != entry["sha256"]:
                raise ValueError(f"Invalid model download: {entry['filename']}")
            temporary.replace(destination)
        finally:
            temporary.unlink(missing_ok=True)


if __name__ == "__main__":
    download_all()
