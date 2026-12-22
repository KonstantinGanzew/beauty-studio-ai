"""Check the deterministic edited-mask round trip from Test-Photoshop.ps1."""
import argparse
import json

import numpy as np
from PIL import Image

from beautystudio.imaging import load_rgb


if __name__ == "__main__":
    from pathlib import Path
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    source, _ = load_rgb(args.directory / "input.png")
    for name in ("effect.png", "result.png"):
        actual, _ = load_rgb(args.directory / name)
        assert np.array_equal(source, actual), f"Proposal mode changed pixels in {name}"
    selection = np.array(Image.open(args.directory / "edited-mask" / "selection.png"))
    expected = np.zeros(source.shape[:2], np.uint8)
    expected[30:36, 20:28] = 255
    assert np.array_equal(selection, expected), "Current edited mask was not exported exactly"
    report = json.loads((args.directory / "report.json").read_text(encoding="utf-8"))
    assert report["image_unchanged"] and report["proposal_analysis"]["review_required"]
    print("PASS: original pixels unchanged; edited Photoshop mask becomes the exact Heal selection.")
