"""Carry dataset license assets alongside local training, exports and reviews."""
import shutil
from pathlib import Path

from beautystudio.model_store import digest
from .data import local_path


def copy_license_assets(info, source, destination):
    for asset in info.get("license_files", []):
        name = asset["path"]
        if Path(name).name != name or Path(name).suffix.lower() not in (".pdf", ".txt"):
            raise ValueError("License assets must be plain PDF or text filenames.")
        path = local_path(source, asset["path"])
        target = (destination / name).resolve()
        if not target.is_relative_to(destination.resolve()):
            raise ValueError("License destination escapes output directory.")
        if digest(path) != asset["sha256"]:
            raise ValueError("Dataset license asset checksum mismatch.")
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists() and digest(target) != asset["sha256"]:
            raise ValueError("Refusing to overwrite a different license asset.")
        if path.resolve() != target.resolve():
            shutil.copyfile(path, target)
