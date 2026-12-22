"""Package the reviewed optional model with its original custom license and attribution."""
import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from beautystudio import __version__
from beautystudio.face_parser import FaceParser
from beautystudio.model_store import ROOT, digest
from scripts.install_face_parser import FILES, MODEL_HASH


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_dir", type=Path)
    args = parser.parse_args()
    model = FaceParser(args.model_dir, "cpu")
    if model.card["sha256"] != MODEL_HASH:
        raise ValueError("Only the reviewed ONNX graph can enter this bundle.")
    model.close()
    attribution = {"name": "EasyPortrait face parsing: ResNet50-v1c + FPN, 1024",
                   "authors": "Alexander Kapitanov, Karina Kvanchiani and EasyPortrait contributors",
                   "source": "https://github.com/hukenovs/easyportrait",
                   "checkpoint_source": model.card["checkpoint_url"],
                   "checkpoint_sha256": model.card["checkpoint_sha256"],
                   "license": "EasyPortrait Public license with attribution and conditions reserved (custom)",
                   "license_files": ["EasyPortrait-en.pdf", "EasyPortrait-ru.pdf"],
                   "changes": "2026-12-21: inference architecture port; strict load of all source tensors; ONNX export with inference batch-normalization folding. No fine-tuning.",
                   "architecture_code": "OpenMMLab MMSegmentation, Apache-2.0; see source THIRD_PARTY_NOTICES.md.",
                   "disclaimer": "Provided as-is without warranties. Experimental prototype; no endorsement by the original authors."}
    card = dict(model.card)
    card.update({"prototype_enabled": True, "quality_status": "experimental",
                 "professional_quality_validated": False,
                 "limitations": ["Inspect the mask: partial tooth coverage and lip-boundary errors are possible.",
                                 "Not a professionally validated Beauty/Fashion model.",
                                 "Eye classes include sclera and iris together."]})
    output = ROOT / "dist" / f"BeautyStudioAI-{__version__}-white-teeth-model.zip"
    output.parent.mkdir(exist_ok=True)
    with ZipFile(output, "w", ZIP_DEFLATED) as archive:
        archive.write(args.model_dir / card["filename"], card["filename"])
        for name in ("EasyPortrait-en.pdf", "EasyPortrait-ru.pdf"):
            path = ROOT / "licenses" / name
            if (path.stat().st_size, digest(path)) != FILES[name]:
                raise ValueError("Original license changed.")
            archive.write(path, name)
        archive.writestr("model-card.json", json.dumps(card, indent=2))
        archive.writestr("ATTRIBUTION.json", json.dumps(attribution, indent=2))
    with output.open("rb") as stream:
        checksum = hashlib.file_digest(stream, "sha256").hexdigest()
    output.with_suffix(".zip.sha256").write_text(f"{checksum}  {output.name}\n", encoding="ascii")
    print(json.dumps({"bundle": str(output), "bytes": output.stat().st_size, "sha256": checksum}))


if __name__ == "__main__":
    main()
