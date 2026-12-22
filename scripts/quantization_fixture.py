"""Independent RGB16 PNG/opacity fixture; no model or photograph is involved."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageCms

from beautystudio.imaging import composite, load_rgb, save_rgb


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['create', 'verify'])
    parser.add_argument('directory', type=Path)
    args = parser.parse_args()
    directory = args.directory
    if args.action == 'create':
        directory.mkdir(parents=True, exist_ok=False)
        profile = ImageCms.ImageCmsProfile(ImageCms.createProfile('sRGB')).tobytes()
        values = np.arange(65536, dtype=np.uint16).reshape(256, 256)
        source = np.stack([values, np.flip(values, 1), np.flip(values, 0)], axis=-1)
        save_rgb(directory / 'fixture.png', source, profile)
        delta = np.random.default_rng(42).integers(-3000, 3001, source.shape)
        effect = np.clip(source.astype(np.int32) + delta, 0, 65535).astype(np.uint16)
        save_rgb(directory / 'effect.png', effect, profile)
        Image.fromarray(np.tile(np.arange(256, dtype=np.uint8), (256, 1))).save(directory / 'mask.png')
        return
    source, _ = load_rgb(directory / 'input.png')
    effect, _ = load_rgb(directory / 'effect.png')
    imported, _ = load_rgb(directory / 'effect-roundtrip.png')
    # Empirical PNG mapping observed in Photoshop 2025 26.9, not a universal
    # specification for every Photoshop version, decoder or image format.
    predicted = np.floor(np.floor(effect.astype(np.float64) / 2) * 65535 / 32768 + .5)
    mapping_error = int(np.abs(imported.astype(np.int32) - predicted).max())
    mask = np.array(Image.open(directory / 'mask.png'))
    data = {'protocol': 'photoshop-rgb16-ramp-v1', 'uses_ai': False,
            'sample_values': 65536, 'effect_delta_limit': 3000,
            'observed_png_mapping': 'floor(floor(png16 / 2) * 65535 / 32768 + 0.5)',
            'import_export_mapping_error': mapping_error, 'runs': []}
    assert mapping_error == 0, 'PNG mapping differs: investigate this Photoshop version.'
    for opacity in (0, 64, 179, 255):
        actual, _ = load_rgb(directory / f'host-{opacity}.png')
        expected = composite(source, effect, mask, opacity / 255)
        difference = actual.astype(np.int32) - expected
        outside = int(np.abs(actual[mask == 0].astype(np.int32) - source[mask == 0]).max())
        maximum = int(np.abs(difference).max())
        assert outside == 0 and maximum <= (0 if opacity == 0 else 3)
        data['runs'].append({'opacity_byte': opacity, 'maximum_error': maximum,
                             'signed_error_min': int(difference.min()),
                             'signed_error_max': int(difference.max()), 'outside_error': outside})
    (directory / 'report.json').write_text(json.dumps(data, indent=2), encoding='utf-8')
    print(json.dumps(data))


if __name__ == '__main__':
    main()
