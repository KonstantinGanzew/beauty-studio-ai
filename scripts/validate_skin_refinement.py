"""Local visual/engineering review. No expert ground-truth accuracy is claimed."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from beautystudio.engines import SkinEngine
from beautystudio.faces import FaceEngine
from beautystudio.imaging import as_rgb8, load_rgb, save_rgb
from beautystudio.model_store import digest
from beautystudio.refinement import SkinRefiner
from scripts.validate_photometric_highres import peak_working_set


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=["auto", "cpu"], default="auto")
    args = parser.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        raise ValueError("Use a new empty review directory.")
    args.output.mkdir(parents=True, exist_ok=True)
    skin, refiner, face = SkinEngine(), SkinRefiner(device=args.device), FaceEngine()
    cases = []
    try:
        for index, path in enumerate(args.input):
            source_digest = digest(path)
            source, _ = load_rgb(path)
            probability = skin.predict(source)
            coarse = np.where(probability >= .55, np.rint(probability * 255), 0).astype(np.uint8)
            refined, report = refiner.refine(source, coarse, probability,
                                             progress=lambda p, s: print(s, flush=True))
            protected = face.protect(source).mask
            coarse[protected > 0] = refined[protected > 0] = 0
            assert not refined[protected > 0].any()
            output = args.output / f"case-{index+1}"
            output.mkdir()
            Image.fromarray(coarse).save(output / "coarse.png")
            Image.fromarray(refined).save(output / "refined.png")
            Image.fromarray(protected).save(output / "protected.png")
            rgb = as_rgb8(source)
            scale = min(1., 1200 / max(rgb.shape[:2]))
            size = (round(rgb.shape[1] * scale), round(rgb.shape[0] * scale))
            image = cv2.resize(rgb, size, interpolation=cv2.INTER_AREA)
            views = []
            for mask in (coarse, refined):
                alpha = cv2.resize(mask, size, interpolation=cv2.INTER_AREA)[..., None].astype(float) / 255 * .5
                views.append(np.rint(image * (1-alpha) + np.array([50, 230, 120]) * alpha).astype(np.uint8))
            save_rgb(output / "comparison.png", np.concatenate(views, axis=1))
            assert digest(path) == source_digest
            entry = {"source": str(path), "source_sha256": source_digest,
                     "width": source.shape[1], "height": source.shape[0],
                     "bit_depth": source.dtype.itemsize * 8, "source_unchanged": True,
                     "protected_pixels": int(np.count_nonzero(protected)),
                     "protected_mask_error": 0, "expert_ground_truth_evaluated": False,
                     "refinement": report}
            (output / "report.json").write_text(json.dumps(entry, ensure_ascii=False, indent=2), encoding="utf-8")
            cases.append(entry)
            print(json.dumps({"case": index+1, "refined_regions": report["refined_regions"],
                              "skipped_regions": report["skipped_regions"], "seconds": report["seconds"]}), flush=True)
    finally:
        skin.close()
        refiner.close()
        face.close()
    report = {"cases": cases, "peak_process_working_set_bytes": peak_working_set()}
    (args.output / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
