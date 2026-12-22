"""Validate saved native neural retouch before opening a new Photoshop document."""
import argparse
import json
from pathlib import Path

import numpy as np

from beautystudio.imaging import composite, load_mask, load_rgb, outside_mask_error
from beautystudio.model_store import digest


def verify_review(source, directory):
    report = json.loads((directory / 'report.json').read_text(encoding='utf-8'))
    if report.get('protocol') != 'retouchformer-native-image-v1' or report.get('source_sha256') != digest(source):
        raise ValueError('Source does not match the saved native retouch review.')
    for name in ('effect.png', 'result.png', 'mask.png', 'protected.png'):
        if digest(directory / name) != report.get('files_sha256', {}).get(name):
            raise ValueError('Retouch review file changed: '+name)
    pixels, profile = load_rgb(source)
    effect, effect_profile = load_rgb(directory / 'effect.png')
    result, result_profile = load_rgb(directory / 'result.png')
    if (pixels.shape != effect.shape or pixels.shape != result.shape or pixels.dtype != effect.dtype
            or pixels.dtype != result.dtype or profile != effect_profile or profile != result_profile
            or list(pixels.shape) != report.get('shape') or str(pixels.dtype) != report.get('dtype')):
        raise ValueError('Source/effect/result geometry, depth or color profile differs.')
    mask = load_mask(directory / 'mask.png', pixels.shape[:2])
    protected = load_mask(directory / 'protected.png', pixels.shape[:2])
    strength = float(report['inference']['strength'])
    if not np.isfinite(strength) or not 0 <= strength <= 1:
        raise ValueError('Invalid retouch strength.')
    if (np.any(mask[protected > 0]) or outside_mask_error(effect, pixels, mask) != 0
            or not np.array_equal(composite(pixels, effect, mask, strength), result)):
        raise ValueError('Saved retouch violates its mask or does not reconstruct the result.')
    return {'source': str(source.resolve()), 'review': str(directory.resolve()),
            'shape': list(pixels.shape), 'dtype': str(pixels.dtype), 'strength': strength}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--review', type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(verify_review(args.input, args.review)))
