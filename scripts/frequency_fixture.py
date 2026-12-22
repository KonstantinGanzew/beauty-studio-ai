"""Create full-range decomposition fixtures or validate Photoshop reconstruction artifacts."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import ImageCms

from beautystudio.imaging import load_rgb, save_rgb
from beautystudio.model_store import digest


def create(output, depth):
    output.mkdir(parents=True, exist_ok=False)
    profile = ImageCms.ImageCmsProfile(ImageCms.createProfile('sRGB')).tobytes()
    dtype = np.uint8 if depth == 8 else np.uint16
    maximum = np.iinfo(dtype).max
    plane = np.arange(65536, dtype=np.uint32).reshape(256, 256) % (maximum+1)
    source = np.stack([plane, np.roll(plane, 23, 0), np.roll(plane, 81, 1)], axis=2).astype(dtype)
    base = (maximum - source).astype(dtype)
    save_rgb(output/'source.png', source, profile)
    save_rgb(output/'base.png', base, profile)
    (output/'fixture.json').write_text(json.dumps({'depth': depth, 'full_range_samples': maximum+1,
        'source_sha256': digest(output/'source.png'), 'base_sha256': digest(output/'base.png'),
        'neural_base': False}), encoding='utf-8')


def verify(output):
    baseline = load_rgb(output/'baseline.png')[0]
    rows = []
    for name in ('reconstructed', 'opacity-0', 'opacity-65', 'undo'):
        image = load_rgb(output/(name+'.png'))[0]
        if image.shape != baseline.shape or image.dtype != baseline.dtype:
            raise ValueError('Host result shape/depth changed.')
        error = int(np.abs(image.astype(np.int32)-baseline.astype(np.int32)).max())
        rows.append({'state': name, 'max_error': error, 'changed_pixels': int(np.any(image != baseline, axis=2).sum())})
    separated = []
    for name in ('without-positive', 'without-negative'):
        image = load_rgb(output/(name+'.png'))[0]
        separated.append({'state': name, 'changed_pixels': int(np.any(image != baseline, axis=2).sum())})
    report = {'protocol': 'photoshop-frequency-native-residuals-v1', 'shape': list(baseline.shape),
              'dtype': str(baseline.dtype), 'reconstruction_states': rows, 'detail_visibility_checks': separated,
              'host': json.loads((output/'host-report.json').read_text(encoding='utf-8-sig'))}
    (output/'verification.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report))
    if any(row['max_error'] for row in rows):
        raise ValueError('Photoshop did not reconstruct the source exactly.')
    if not report['host']['single_undo']:
        raise ValueError('Single undo did not remove the whole frequency group.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['create','verify'])
    parser.add_argument('output',type=Path)
    parser.add_argument('--depth',type=int,choices=[8,16],default=16)
    args = parser.parse_args()
    create(args.output,args.depth) if args.action == 'create' else verify(args.output)
