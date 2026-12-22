"""Measure representable correction using references, never as a retouching predictor.

An oracle receives the target photograph. It measures the renderer/grid ceiling,
not learned performance; test-split images are deliberately excluded.
"""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import time

import cv2
import numpy as np

from beautystudio.model_store import digest
from beautystudio.photometric import LUMA, srgb_to_linear
from training.field_inference import measure_pair
from training.paired_data import read_pair

PROTOCOL = 'photometric-oracle-capacity-v1:'


def reference_field(source, target, editable, protected, module, limit=.8, stride=8):
    if (source.dtype != np.uint8 or target.dtype != np.uint8 or source.shape != target.shape
            or source.ndim != 3 or source.shape[2] != 3 or module not in ('skin_tone', 'dodge_burn')
            or editable.dtype != np.bool_ or protected.dtype != np.bool_
            or editable.shape != source.shape[:2] or protected.shape != editable.shape
            or stride not in (1, 8) or any(size % stride for size in editable.shape)
            or not np.isfinite(limit) or not 0 < limit <= 1):
        raise ValueError('Expected aligned RGB8 references, masks and a supported grid.')
    original, desired = srgb_to_linear(source / 255), srgb_to_linear(target / 255)
    valid = (original.max(-1) < .98) & (desired.max(-1) < .98) & editable & ~protected
    if module == 'dodge_burn':
        before, after = (original * LUMA).sum(-1), (desired * LUMA).sum(-1)
        valid &= (before > .003) & (after > .003)
        exact = np.log2(np.maximum(after, .001) / np.maximum(before, .001))[..., None]
    else:
        valid &= (original.min(-1) > .003) & (desired.min(-1) > .003)
        before, after = np.maximum(original, .001), np.maximum(desired, .001)
        exact = (np.log2(after[..., [0, 2]] / after[..., 1:2])
                 - np.log2(before[..., [0, 2]] / before[..., 1:2]))
    height, width = editable.shape
    channels = exact.shape[-1]
    counts = valid.reshape(height // stride, stride, width // stride, stride).mean((1, 3))
    weighted = (exact * valid[..., None]).reshape(height // stride, stride, width // stride, stride, channels).mean((1, 3))
    coarse = weighted / np.maximum(counts[..., None], 1e-8)
    clipped = int(np.count_nonzero(np.abs(coarse) > limit))
    coarse = np.clip(coarse, -limit, limit).astype(np.float32)
    field = cv2.resize(coarse, (width, height), interpolation=cv2.INTER_LINEAR)
    if field.ndim == 2:
        field = field[..., None]
    return field, {'valid_pixels': int(valid.sum()), 'target_grid_samples_clipped': clipped,
                   'reference_used_at_inference': True, 'stride': stride}


def summarize_rows(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[(row['module'], row['split'], row['pair_kind'], row['stride'])].append(row)
    output = []
    for (module, split, kind, stride), values in sorted(groups.items()):
        before = sum(v['target_error_before_sum'] for v in values)
        after = sum(v['target_error_after_sum'] for v in values)
        count = sum(v['feature_values'] for v in values)
        output.append({'module': module, 'split': split, 'kind': kind, 'stride': stride,
                       'pairs': len(values), 'before': before / max(1, count),
                       'after': after / max(1, count), 'improvement': 1-after/before if before else None,
                       'max_identity_mean_rgb_change': max(v['mean_editable_rgb_change'] for v in values) if kind == 'identity' else None,
                       'outside_max_error': max(v['outside_max_rgb_error'] for v in values),
                       'protected_max_error': max(v['protected_max_rgb_error'] for v in values)})
    return output


def audit(manifests, output, subjects=16):
    if output.exists() or not 1 <= subjects <= 64:
        raise ValueError('Use a new report and 1..64 subjects per split.')
    output.parent.mkdir(parents=True, exist_ok=True)
    rows, provenance = [], []
    started = time.perf_counter()
    for path in manifests:
        data = json.loads(path.read_text(encoding='utf-8'))
        if data.get('protocol') != 'portrait-photometric-pairs-v1:' or data['task'] not in ('skin_tone', 'dodge_burn'):
            raise ValueError('Only the declared synthetic portrait protocol is supported.')
        module = data['task']
        provenance.append({'manifest': str(path), 'sha256': digest(path), 'dataset': data['dataset']})
        for split in ('train', 'validation'):
            identifiers = sorted({r['subject_id'] for r in data['samples'] if r['split'] == split},
                                 key=lambda s: hashlib.sha256((PROTOCOL + s).encode()).hexdigest())[:subjects]
            if len(identifiers) != subjects:
                raise ValueError('Insufficient subjects in the declared split.')
            selected = [r for r in data['samples'] if r['split'] == split and r['subject_id'] in identifiers]
            for record in selected:
                source, target, editable, protected = read_pair(path.parent, record)
                for stride in (1, 8):
                    field, details = reference_field(source, target, editable, protected, module, stride=stride)
                    metrics, _ = measure_pair(source, target, editable, protected, field, module, record['pair_kind'])
                    assert metrics['outside_max_rgb_error'] == metrics['protected_max_rgb_error'] == 0
                    rows.append({'module': module, 'split': split, 'id': record['id'], **details, **metrics})
            print(json.dumps({'module': module, 'split': split, 'subjects': subjects, 'pairs': len(selected)}), flush=True)
    report = {'protocol': PROTOCOL, 'reference_access_required': True, 'learned_prediction': False,
              'test_inference_used': False, 'optimizer_steps': 0, 'production_enabled': False,
              'professional_quality_verified': False, 'selection': 'First subject IDs by fixed SHA256 order; train/validation only.',
              'manifests': provenance, 'summary': summarize_rows(rows), 'rows': rows,
              'seconds': time.perf_counter()-started,
              'source_sha256': digest(Path(__file__)),
              'limitation': 'Synthetic-reference oracle bounds representable corrections; cannot be used without the target.'}
    output.write_text(json.dumps(report, indent=2, allow_nan=False), encoding='utf-8')
    print(json.dumps({'report': str(output), 'summary': report['summary']}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('manifests', type=Path, nargs='+')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--subjects', type=int, default=16)
    args = parser.parse_args()
    audit(args.manifests, args.output, args.subjects)
