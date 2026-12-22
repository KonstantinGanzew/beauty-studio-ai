"""Real model integration smoke test. Test images are never uploaded."""
import argparse
import json
from threading import Event

import numpy as np
from PIL import Image, ImageDraw

from beautystudio.engines import Engines
from beautystudio.imaging import orient_cli_image
from beautystudio.model_store import ROOT
from beautystudio.pipeline import RunOptions, run_pipeline

parser = argparse.ArgumentParser()
parser.add_argument("--device", choices=["auto", "cpu"], default="cpu")
args = parser.parse_args()
artifacts = ROOT / ".artifacts"
source = artifacts / "astronaut.png"
if not source.is_file():
    raise SystemExit("Run Smoke-Models.ps1 to download the public NASA test portrait.")
engines = Engines(device=args.device)
reports = {}
try:
    skin = artifacts / "skin-smoke-2"
    skin.mkdir(exist_ok=True)
    orient_cli_image(source, skin / "input.png")
    reports["skin"] = run_pipeline(skin, RunOptions(module="skin_mask"), engines, Event(),
                                   lambda p, s: print(s, flush=True))
    heal = artifacts / "heal-smoke"
    heal.mkdir(exist_ok=True)
    with Image.open(skin / "input.png") as portrait:
        altered = portrait.copy()
        ImageDraw.Draw(altered).ellipse((221, 94, 229, 102), fill=(160, 35, 45))
        altered.save(heal / "input.png", icc_profile=portrait.info.get("icc_profile"))
        mask = Image.new("L", portrait.size)
        ImageDraw.Draw(mask).ellipse((218, 91, 232, 105), fill=255)
        mask.save(heal / "selection.png")
    reports["heal"] = run_pipeline(heal, RunOptions(module="heal", strength=.8), engines, Event(),
                                   lambda p, s: print(s, flush=True))
    with Image.open(heal / "result.png") as output:
        assert not np.array_equal(np.array(output), np.array(altered))
    assert reports["heal"]["outside_mask_max_error"] == 0
    assert reports["skin"]["masked_pixels"] > 100
    (artifacts / "model-smoke.json").write_text(json.dumps(reports, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(reports, ensure_ascii=False, indent=2))
finally:
    engines.close()
