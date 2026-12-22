"""Validate a saved neural decomposition before creating a Photoshop document."""
import argparse
import json
from pathlib import Path

from beautystudio.imaging import load_rgb
from beautystudio.model_store import digest


def verify_review(source, directory):
    report = json.loads((directory / 'report.json').read_text(encoding='utf-8'))
    base = directory / 'base.png'
    if (report.get('protocol') != 'neural-frequency-review-v1'
            or report.get('source_sha256') != digest(source)
            or report.get('files_sha256', {}).get('base.png') != digest(base)
            or report.get('reconstruction_max_error') != 0
            or report.get('outside_support_error') != 0):
        raise ValueError('Source or base does not match the saved frequency review.')
    pixels, profile = load_rgb(source)
    structure, base_profile = load_rgb(base)
    if (pixels.shape != structure.shape or pixels.dtype != structure.dtype
            or list(pixels.shape) != report.get('shape') or str(pixels.dtype) != report.get('dtype')
            or profile != base_profile):
        raise ValueError('Source/base geometry, depth or color profile differs.')
    return {'source': str(source.resolve()), 'base': str(base.resolve()),
            'shape': list(pixels.shape), 'dtype': str(pixels.dtype)}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--review', type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(verify_review(args.input, args.review)))
