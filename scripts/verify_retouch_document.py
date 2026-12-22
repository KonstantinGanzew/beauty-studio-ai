"""Check exported Photoshop retouch, mask, opacity and document-history restoration."""
import argparse
import json
from pathlib import Path

import numpy as np

from beautystudio.imaging import load_mask, load_rgb, outside_mask_error
from beautystudio.model_store import digest
from scripts.retouch_document import verify_review


def max_error(first, second):
    return max(int(np.abs(first[top:top+256].astype(np.int32)-second[top:top+256].astype(np.int32)).max())
               for top in range(0, first.shape[0], 256))


def verify(source, review, output):
    paths = verify_review(source, review)
    host = json.loads((output / 'host-report.json').read_text(encoding='utf-8'))
    if not (host['has_user_mask'] and host['single_history_entry'] and host['undo_verified'] and host['layers'] == 2):
        raise ValueError('Photoshop did not preserve the editable layer, mask or history contract.')
    baseline, _ = load_rgb(output / 'baseline.png')
    result, _ = load_rgb(output / 'result.png')
    expected, _ = load_rgb(review / 'result.png')
    mask = load_mask(review / 'mask.png', baseline.shape[:2])
    if paths['strength'] != 1 or np.any((mask != 0) & (mask != 255)):
        raise ValueError('This numerical Photoshop verifier requires full strength and a binary mask.')
    if result.dtype != baseline.dtype or result.shape != baseline.shape:
        raise ValueError('Photoshop output geometry or bit depth changed.')
    tolerance = 0 if baseline.dtype == np.uint8 else 3
    result_error = max_error(result, expected)
    outside = outside_mask_error(result, baseline, mask)
    del expected
    errors = {}
    for name in ('opacity-0', 'undo'):
        values, _ = load_rgb(output / (name+'.png'))
        errors[name] = max_error(values, baseline)
        del values
    half, _ = load_rgb(output / 'opacity-half.png')
    half_error = 0
    # Photoshop stores opacity as a byte: 50 percent is 128/255.
    for top in range(0, baseline.shape[0], 256):
        before, after = baseline[top:top+256].astype(np.float64), result[top:top+256].astype(np.float64)
        expected = np.rint(before+(after-before)*128/255).astype(baseline.dtype)
        half_error = max(half_error, max_error(half[top:top+256], expected))
    if result_error > tolerance or outside or any(errors.values()) or half_error > max(1, tolerance):
        raise ValueError(f'Photoshop pixel verification failed: result={result_error}, outside={outside}, undo/zero={errors}, half={half_error}')
    document = Path(host['output'])
    report = {'protocol': 'retouchformer-photoshop-document-v1', 'photoshop': host['version'],
              'source_sha256': digest(source), 'shape': paths['shape'], 'dtype': paths['dtype'],
              'layer_count': host['layers'], 'editable_mask': host['has_user_mask'],
              'single_history_entry': host['single_history_entry'], 'undo_method': host['undo_method'],
              'outside_mask_max_error_against_ps_baseline': outside, 'result_max_error_against_python': result_error,
              'opacity_half_max_error': half_error, 'opacity_zero_max_error': errors['opacity-0'],
              'undo_max_error': errors['undo'], 'source_unchanged': True,
              'files_sha256': {name: digest(output / name) for name in ('baseline.png', 'result.png', 'undo.png', 'opacity-0.png', 'opacity-half.png', 'host-report.json')},
              'psd': document.name, 'psd_sha256': digest(document),
              'limitation': 'RGB16 PNG import/export uses Photoshop native 15+1-bit quantization. No professional quality or Photoshop 2021 compatibility claim.'}
    (output / 'verification.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps({key: value for key, value in report.items() if key != 'files_sha256'}))
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--review', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    verify(args.input, args.review, args.output)
