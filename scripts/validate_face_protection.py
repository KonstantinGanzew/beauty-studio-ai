"""Technical landmark/protection checks on the public NASA fixture, not a beauty benchmark."""
import json
import time
from threading import Event

import numpy as np
from PIL import Image

from beautystudio.engines import Engines
from beautystudio.faces import FaceEngine
from beautystudio.model_store import ROOT
from beautystudio.pipeline import RunOptions, protection_preview, run_pipeline

directory = ROOT / ".artifacts" / "face-validation"
directory.mkdir(parents=True, exist_ok=True)
fixture = ROOT / ".artifacts" / "astronaut.png"
if not fixture.is_file():
    raise SystemExit("Run scripts/Smoke-Models.ps1 first to obtain the public test photograph.")
source = np.array(Image.open(fixture).convert("RGB"))
assert source.shape == (512, 512, 3)
face = FaceEngine()
engines = Engines(device="auto")
try:
    started = time.perf_counter()
    original = face.protect(source)
    assert original.accepted == 1, "Expected the single visible fixture face."
    # Manually chosen interior anchors visible in the NASA fixture, independent
    # of the model's predicted landmark coordinates. These are not dense labels.
    anchors = {"eye_viewer_left": (202, 101), "eye_viewer_right": (248, 103),
               "brow_viewer_left": (202, 91), "brow_viewer_right": (249, 94),
               "mouth": (224, 145)}
    for name, (x, y) in anchors.items():
        assert original.mask[y, x] == 255, f"Protected anchor missed: {name}"
    for x, y in ((195, 126), (225, 83), (223, 170)):
        assert original.mask[y, x] == 0, "Protection incorrectly covers a control skin point."
    protection_preview(source, original.mask, directory / "single-protection.png", None)
    # Two crops of the same public photograph test multiple detections, not
    # performance across people, demographic groups, poses or independent photos.
    crop = source[40:200, 150:305]
    two = np.concatenate([crop, crop[:, ::-1]], axis=1)
    multiple = face.protect(two)
    assert multiple.accepted == 2, f"Expected two visible fixture faces, got {multiple.accepted}."
    assert multiple.mask[:, :crop.shape[1]].any() and multiple.mask[:, crop.shape[1]:].any()
    protection_preview(two, multiple.mask, directory / "two-protection.png", None)
    # Upscaling is only a coordinate/memory check, not true high-resolution detail.
    large_image = Image.new("RGB", (6000, 4000), (125, 125, 125))
    enlarged = Image.fromarray(source).resize((3072, 3072), Image.Resampling.LANCZOS)
    large_image.paste(enlarged, (1200, 400))
    large = np.array(large_image)
    large_protection = face.protect(large)
    assert large_protection.accepted == 1
    for name, (x, y) in anchors.items():
        assert large_protection.mask[400 + y * 6, 1200 + x * 6] == 255, f"High-res anchor missed: {name}"
    protection_preview(large, large_protection.mask, directory / "24mp-protection.png", None)
    del large, large_image, enlarged
    # Deliberately select an eye AND nearby skin. The eye must remain untouched
    # while the allowed patch goes through the real neural Heal engine.
    job = directory / "heal"
    job.mkdir(exist_ok=True)
    Image.fromarray(source).save(job / "input.png")
    selection = np.zeros((512, 512), np.uint8)
    selection[96:107, 196:210] = 255
    selection[119:127, 188:196] = 255
    Image.fromarray(selection).save(job / "selection.png")
    report = run_pipeline(job, RunOptions(module="heal", strength=1, skin_only=False),
                          engines, Event(), lambda *_: None)
    result = np.array(Image.open(job / "result.png"))
    protected = np.array(Image.open(job / "protected.png"))
    final_mask = np.array(Image.open(job / "mask.png"))
    assert report["excluded_by_protection"] > 0 and report["masked_pixels"] > 0
    assert report["protected_max_error"] == report["outside_mask_max_error"] == 0
    assert np.array_equal(result[protected > 0], source[protected > 0])
    assert np.any(result[final_mask > 0] != source[final_mask > 0])
    summary = {"single_face": original.accepted, "multiple_faces": multiple.accepted,
               "24mp_faces": large_protection.accepted, "manual_anchor_checks": "passed",
               "24mp_search_windows": large_protection.search_windows,
               "24mp_raw_candidates": large_protection.raw_candidates,
               "protected_max_error": report["protected_max_error"],
               "outside_mask_max_error": report["outside_mask_max_error"],
               "excluded_from_selection": report["excluded_by_protection"],
               "heal_provider": report["heal_provider"],
               "total_seconds": round(time.perf_counter() - started, 3),
               "quality_scope": "Technical fixture checks; no dense face-part or professional retouch evaluation."}
    (directory / "report.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
finally:
    face.close()
    engines.close()
