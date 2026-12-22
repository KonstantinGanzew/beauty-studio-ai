"""Verify production-pipeline masks against independent evaluation predictions on selected cases."""
import argparse
import json
from pathlib import Path
from threading import Event

import numpy as np
from PIL import Image

from beautystudio.engines import Engines
from beautystudio.imaging import load_rgb, save_rgb
from beautystudio.model_store import digest
from beautystudio.pipeline import RunOptions, run_pipeline
from training.data import local_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('evaluation', type=Path)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        raise ValueError('Use a new empty output directory.')
    report = json.loads((args.evaluation / 'report.json').read_text())
    manifest = json.loads(args.manifest.read_text())
    if digest(args.manifest) != report['manifest_sha256']:
        raise ValueError('Manifest differs from evaluation.')
    # First case and the worst IoU regression, selected for engineering consistency, never tuning.
    worst = min(report['per_image'], key=lambda row: row['methods']['full_frame']['iou'] - row['methods']['mediapipe']['iou'])
    selected = {row['id']: row for row in (report['per_image'][0], worst)}
    records = {row['id']: row for row in manifest['samples']}
    args.output.mkdir(parents=True, exist_ok=True)
    engine, results = Engines(device='auto'), []
    try:
        for identifier, evaluated in selected.items():
            record = records[identifier]
            source_path = local_path(args.manifest.resolve().parent, record['image'])
            if digest(source_path) != record['image_sha256']:
                raise ValueError('Source bytes changed.')
            source = np.array(Image.open(source_path))
            reference = np.array(Image.open(args.evaluation / evaluated['assets'] / 'full_frame.png')) > 0
            for depth in (8, 16):
                folder = args.output / f'{identifier}-rgb{depth}'
                folder.mkdir()
                original = source if depth == 8 else source.astype(np.uint16) * 257
                save_rgb(folder / 'input.png', original, None)
                actual_report = run_pipeline(folder, RunOptions(module='skin_mask', region='face', detail_skin=True,
                                              feather=0, threshold=.55), engine, Event(), lambda *args: None)
                actual = np.array(Image.open(folder / 'mask.png')) > 0
                assert np.array_equal(actual, reference)
                result, _ = load_rgb(folder / 'result.png')
                assert np.array_equal(result, original)
                results.append({'id': identifier, 'bit_depth': depth, 'mask_matches_evaluation': True,
                                'photo_unchanged': True, 'provider': actual_report['skin_provider']})
    finally:
        engine.close()
    (args.output / 'verification.json').write_text(json.dumps(results, indent=2))
    print(json.dumps(results))


if __name__ == '__main__':
    main()
