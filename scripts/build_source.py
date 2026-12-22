"""Package only source, documentation and model metadata, never local photos/tokens."""
import hashlib
import zipfile

from beautystudio.model_store import ROOT
from beautystudio import __version__

included = ["beautystudio", "extension", "scripts", "tests", "docs", "licenses", "training", "data/examples"]
files = [ROOT / name for name in ("README.md", "LICENSE", "THIRD_PARTY_NOTICES.md", ".gitignore",
                                "pyproject.toml", "requirements.txt", "requirements-dev.txt",
                                "requirements.lock.txt", "requirements-training.txt", "requirements-eye-export.txt",
                                "requirements-periorbital-export.txt", "requirements-marigold-research.txt",
                                "requirements-marigold-research.lock.txt", "models/manifest.json",
                                "data/catalog.json")]
for folder in included:
    files.extend(path for path in (ROOT / folder).rglob("*") if path.is_file()
                 and "__pycache__" not in path.parts and path.suffix not in (".pyc", ".log")
                 and path.name != "installed-config.json")
destination = ROOT / "dist"
destination.mkdir(exist_ok=True)
archive = destination / f"BeautyStudioAI-{__version__}-source.zip"
with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as bundle:
    for path in sorted(files):
        bundle.write(path, "BeautyStudioAI/" + path.relative_to(ROOT).as_posix())
with archive.open("rb") as stream:
    checksum = hashlib.file_digest(stream, "sha256").hexdigest()
archive.with_suffix(".zip.sha256").write_text(f"{checksum}  {archive.name}\n", encoding="ascii")
print(f"Created {archive.name}: {len(files)} source files, {archive.stat().st_size} bytes")
