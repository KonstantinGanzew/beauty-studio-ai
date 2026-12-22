"""Geometry/memory smoke on 24 MP synthetic texture, not a beauty-quality benchmark."""
import json
from threading import Event

import numpy as np
from PIL import Image

from beautystudio.engines import Engines
from beautystudio.model_store import ROOT
from beautystudio.pipeline import RunOptions, run_pipeline

directory = ROOT / ".artifacts" / "highres-24mp"
directory.mkdir(exist_ok=True)
height, width = 4000, 6000
image = np.empty((height, width, 3), dtype=np.uint8)
x = np.arange(width, dtype=np.float32)
for y in range(height):
    texture = np.sin(x * 1.7 + y * .9) * 3
    image[y] = np.clip(np.array([177, 139, 119]) + texture[:, None], 0, 255)
image[1980:1990, 2960:2970] = [190, 30, 45]
mask = np.zeros((height, width), dtype=np.uint8)
mask[1978:1992, 2958:2972] = 255
Image.fromarray(image).save(directory / "input.png")
Image.fromarray(mask).save(directory / "selection.png")
del image, mask
engines = Engines(device="cpu")
try:
    report = run_pipeline(directory, RunOptions(module="heal", skin_only=False), engines,
                          Event(), lambda p, s: print(s, flush=True))
    assert report["width"] == width and report["height"] == height
    assert report["outside_mask_max_error"] == 0
    print(json.dumps(report, ensure_ascii=False, indent=2))
finally:
    engines.close()
