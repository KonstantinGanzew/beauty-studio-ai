import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from beautystudio.imaging import load_rgb

directory = Path(sys.argv[1])
actual, _ = load_rgb(directory / "host-result.png")
expected, _ = load_rgb(directory / "result.png")
mask = np.array(Image.open(directory / "mask.png"))
source, _ = load_rgb(directory / "input.png")
assert actual.dtype == expected.dtype == source.dtype, "Sample depth changed"
error = np.abs(actual.astype(np.int32) - expected.astype(np.int32))
assert np.array_equal(actual[mask == 0], source[mask == 0]), "Photoshop changed unmasked pixels"
# An independent 65,536-value ramp reproduces a 3-level RGB16 difference
# without inference (Test-PhotoshopQuantization.ps1). Photoshop's PNG import,
# native sample grid and masked compositing introduce separate rounding steps.
# This is an observed bound for these integration fixtures, not a quality score
# or a guarantee for other blending settings. Outside/protection remain exact.
tolerance = 3 if actual.dtype == np.uint16 else 2
assert error.max() <= tolerance, f"Layer alignment / mask mismatch: max error {error.max()}"
report = json.loads((directory / "report.json").read_text(encoding="utf-8"))
if report["module"] == "defect_mask":
    assert np.array_equal(actual, source), "A proposal-only layer changed Photoshop image pixels"
protected = np.array(Image.open(directory / "protected.png"))
assert np.array_equal(actual[protected > 0], source[protected > 0]), "Photoshop changed protected pixels"
metrics = {"bit_depth": actual.dtype.itemsize * 8, "maximum_difference": int(error.max()), "tolerance": tolerance,
           "outside_mask_error": 0, "protected_error": 0,
           "non_8bit_samples": int(np.count_nonzero(actual % 257)) if actual.dtype == np.uint16 else None}
(directory / "host-comparison.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
print(f"Photoshop composite matches preview (max RGB difference {error.max()}, outside mask 0).")
