"""Exercise RGB16 transport/inference at native resolution, not beauty quality."""
import argparse
import json
from pathlib import Path
from threading import Event

import cv2
import numpy as np
from PIL import Image

from beautystudio.engines import Engines
from beautystudio.imaging import load_rgb, png_bit_depth, save_rgb
from beautystudio.model_store import digest
from beautystudio.pipeline import RunOptions, run_pipeline
from scripts.make_rgb16_fixture import make_fixture
from scripts.validate_photometric_highres import peak_working_set


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--editable", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=["auto", "cpu"], default="auto")
    parser.add_argument("--detail-skin", action="store_true")
    args = parser.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        raise ValueError("Use a new empty validation directory.")
    args.output.mkdir(parents=True, exist_ok=True)
    original_digest = digest(args.source)
    original, profile = load_rgb(args.source)
    source = make_fixture(original)
    del original
    save_rgb(args.output / "input.png", source, profile)
    encoded_digest = digest(args.output / "input.png")
    height, width = source.shape[:2]
    editable = np.array(Image.open(args.editable).convert("L"))
    if editable.shape != (height, width):
        raise ValueError("Editable mask must have the source geometry.")
    distance = cv2.distanceTransform((editable > 0).astype(np.uint8), cv2.DIST_L2, 3)
    y, x = np.unravel_index(distance.argmax(), distance.shape)
    if distance[y, x] < 16:
        raise ValueError("Fixture needs an interior skin region.")
    mask = np.zeros((height, width), np.uint8)
    mask[y-6:y+6, x-6:x+6] = 255
    Image.fromarray(mask).save(args.output / "selection.png")
    del distance, editable, mask, source
    engines = Engines(device=args.device)
    try:
        report = run_pipeline(args.output, RunOptions(module="heal", photoshop_composite=True, detail_skin=args.detail_skin),
                              engines, Event(), lambda p, s: print(f"{p:.0%}: {s}", flush=True))
    finally:
        engines.close()
    assert report["bit_depth"] == 16
    assert report["outside_mask_max_error"] == report["protected_max_error"] == 0
    for name in ("input.png", "effect.png", "result.png"):
        assert png_bit_depth(args.output / name) == 16
    result, result_profile = load_rgb(args.output / "result.png")
    assert result_profile == profile
    restored, restored_profile = load_rgb(args.output / "input.png")
    assert result.dtype == restored.dtype == np.uint16 and restored_profile == profile
    mask = np.array(Image.open(args.output / "mask.png")) > 0
    assert np.array_equal(restored[~mask], result[~mask])
    assert np.any(result[mask] != restored[mask])
    non_8bit = int(np.count_nonzero(result[mask] % 257))
    assert non_8bit > 0
    assert original_digest == digest(args.source)
    assert encoded_digest == digest(args.output / "input.png")
    metrics = {"purpose": __doc__, "native_resolution": True,
               "native_16bit_capture": False, "fixture": "RGB8 photograph plus deterministic sub-8-bit test levels",
               "beauty_quality_evaluated": False, "width": width, "height": height,
               "bit_depth": 16, "selection_center_xy": [int(x), int(y)],
               "encoded_input_bytes": (args.output / "input.png").stat().st_size,
               "result_masked_samples_not_on_8bit_grid": non_8bit,
               "source_unchanged": True, "profile_preserved": True,
               "peak_process_working_set_bytes": peak_working_set(), "pipeline": report}
    (args.output / "validation.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({key: value for key, value in metrics.items() if key != "pipeline"}), flush=True)


if __name__ == "__main__":
    main()
