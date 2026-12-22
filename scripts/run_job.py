"""Run inference on an already exported job (used by the Photoshop integration test)."""
import argparse
import json
from pathlib import Path
from threading import Event

from beautystudio.engines import Engines
from beautystudio.pipeline import RunOptions, run_pipeline

parser = argparse.ArgumentParser()
parser.add_argument("directory", type=Path)
parser.add_argument("--device", default="cpu", choices=["auto", "cpu"])
parser.add_argument("--module", default="heal", choices=["skin_mask", "heal", "white_teeth", "defect_mask", "portrait_volumes"])
parser.add_argument("--detail-skin", action="store_true")
args = parser.parse_args()
engines = Engines(device=args.device)
try:
    result = run_pipeline(args.directory, RunOptions(module=args.module, photoshop_composite=True, detail_skin=args.detail_skin,
                          region='face' if args.module == 'portrait_volumes' else 'both',
                          feather=0 if args.module == "defect_mask" else 1 if args.module == "white_teeth" else 2), engines, Event(),
                          lambda p, s: print(s, flush=True))
    print(json.dumps({key: result[key] for key in ('module', 'width', 'height', 'bit_depth', 'masked_pixels',
                     'outside_mask_max_error', 'protected_max_error', 'seconds', 'skin_provider', 'heal_provider')},
                     ensure_ascii=False))
finally:
    engines.close()
