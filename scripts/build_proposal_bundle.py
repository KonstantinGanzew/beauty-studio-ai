"""Package the pinned detector, publisher notice and editable-proposal use description."""
import argparse
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from beautystudio import __version__
from beautystudio.blemish_proposals import BlemishCandidate
from beautystudio.model_store import ROOT, digest
from scripts.install_blemish_proposals import FILES


def build(source, output):
    if output.exists():
        raise ValueError("Use a new bundle filename.")
    for name, expected in FILES.items():
        if ((source / name).stat().st_size, digest(source / name)) != expected:
            raise ValueError(f"Pinned proposal artifact mismatch: {name}")
    candidate = BlemishCandidate(source, "cpu")
    candidate.session = None
    attribution = {"authors": "Alibaba, Inc. and its affiliates; ModelScope contributors",
                   "source": "https://www.modelscope.cn/models/iic/cv_unet_skin_retouching_torch",
                   "revision": "v1.0.4", "license": "Apache-2.0 as declared by the pinned publisher model card",
                   "purpose": "editable-region-proposals-only", "review_required": True,
                   "changes": "DetectionUNet inference port and ONNX export; native overlapping tiles, skin gating and face-feature protection in BEAUTY STUDIO AI.",
                   "limitations": "May include moles, freckles, makeup and hair. Not reviewed defect labels. Does not authorize automatic Heal.",
                   "training_data_note": "Publisher describes FFHQ, Internet images and synthetic blemishes. No source training photos are included or relicensed here.",
                   "disclaimer": "Provided as-is; no endorsement by the publisher. Professional retouching quality is not validated."}
    output.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(output, "w", ZIP_DEFLATED) as bundle:
        for name in sorted(set(FILES) | {"model-card.json"}):
            bundle.write(source / name, name)
        bundle.writestr("ATTRIBUTION.json", json.dumps(attribution, ensure_ascii=False, indent=2))
    with ZipFile(output) as bundle:
        if bundle.testzip() is not None:
            raise ValueError("Proposal bundle CRC check failed.")
    checksum = digest(output)
    output.with_suffix(".zip.sha256").write_text(f"{checksum}  {output.name}\n", encoding="ascii")
    print(json.dumps({"bundle": output.name, "bytes": output.stat().st_size, "sha256": checksum}))
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT / "runs/modelscope-blemish/onnx")
    parser.add_argument("--output", type=Path, default=ROOT / f"dist/BeautyStudioAI-{__version__}-blemish-proposals-model.zip")
    args = parser.parse_args()
    build(args.source, args.output)
