"""Prepare/review partial vessel labels with the local versioned annotation editor."""
import argparse
import json
from pathlib import Path
import shutil

import numpy as np
from PIL import Image

from beautystudio.model_store import ROOT, digest
from .annotation import AnnotationStore, decode_runs
from .data import local_path
from .vessel_annotations import load_patches, rasterize


def encode_runs(labels):
    flat = labels.ravel()
    boundaries = np.r_[0, np.flatnonzero(flat[1:] != flat[:-1]) + 1, flat.size]
    return [[int(start), int(end - start), int(flat[start])] for start, end in zip(boundaries[:-1], boundaries[1:], strict=True)
            if flat[start]]


def label_geometry(labels):
    """Lossless native-pixel conversion to existing stroke/polygon annotations.

    Zero-radius horizontal strokes and one-row rectangles preserve holes and all
    three label states; no contour smoothing or unknown-to-negative conversion.
    """
    if labels.ndim != 2 or labels.dtype != np.uint8 or not np.isin(labels, [0, 1, 2]).all():
        raise ValueError('Expected editor labels 0 unknown, 1 vessel, 2 retained.')
    positive, negative = [], []
    for y, line in enumerate(labels):
        boundaries = np.r_[0, np.flatnonzero(line[1:] != line[:-1]) + 1, len(line)]
        for start, end in zip(boundaries[:-1], boundaries[1:], strict=True):
            left, right, value = int(start), int(end - 1), int(line[start])
            if value == 1:
                points = [[left, y]] if left == right else [[left, y], [right, y]]
                positive.append({'points': points, 'radius': 0})
            elif value == 2:
                negative.append([[left, y], [right, y], [right, y], [left, y]])
    geometry = {'id': 'pixel-roundtrip', 'positive_strokes': positive, 'negative_polygons': negative}
    expected = np.where(labels == 0, 255, np.where(labels == 1, 1, 0)).astype(np.uint8)
    if not np.array_equal(rasterize(geometry, labels.shape), expected):
        raise ValueError('Partial pixel labels did not survive geometry conversion.')
    return positive, negative


def prepare(manifest, annotations, output):
    patches = load_patches(manifest, annotations)
    output.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(manifest, output / 'source-manifest.json')
    shutil.copyfile(annotations, output / 'seed-annotations.json')
    shutil.copyfile(ROOT / 'licenses/Commons-eye-vessel-attribution.txt', output / 'ATTRIBUTION.txt')
    samples = []
    for patch in patches:
        name = patch.identifier + '.png'
        Image.fromarray(patch.rgb).save(output / name)
        samples.append({'id': patch.identifier, 'image': name, 'image_sha256': digest(output / name),
                        'width': patch.rgb.shape[1], 'height': patch.rgb.shape[0],
                        'source_metadata': patch.metadata,
                        'attribution': {key: patch.metadata[key] for key in ('author', 'license', 'source_page', 'license_url')}})
    workspace = {'format_version': 1, 'kind': 'annotation-workspace', 'task': 'partial-vessels',
                 'dataset': {'id': 'commons-eye-vessel-review-v1', 'license': 'CC BY-SA 3.0 / public domain; see source credits',
                             'grouping_unit': 'source-author', 'grouping_reviewed': False},
                 'samples': samples, 'source_manifest_sha256': digest(manifest),
                 'seed_annotation_sha256': digest(annotations), 'reserved_source_loaded': False,
                 'seed_kind': 'Assistant sparse draft; no expert verification, not neural segmentation output.'}
    path = output / 'workspace.json'
    path.write_text(json.dumps(workspace, indent=2), encoding='utf-8')
    store = AnnotationStore(path)
    for patch in patches:
        state = store.get(patch.identifier)
        editor_labels = np.where(patch.labels == 255, 0, np.where(patch.labels == 1, 1, 2)).astype(np.uint8)
        state.update(runs=encode_runs(editor_labels), note='Imported assistant draft; inspect every marked area before review.')
        store.save(patch.identifier, state)
    result = {'patches': len(samples), 'status': 'draft', 'expert_verified': False, 'reserved_source_loaded': False}
    print(json.dumps(result))
    return path


def export_annotations(workspace, output, include_drafts=False):
    store = AnnotationStore(workspace)
    if store.manifest.get('task') != 'partial-vessels':
        raise ValueError('Expected a partial vessel annotation workspace.')
    seed_path = local_path(store.root, 'seed-annotations.json')
    source_path = local_path(store.root, 'source-manifest.json')
    if (digest(seed_path) != store.manifest['seed_annotation_sha256']
            or digest(source_path) != store.manifest['source_manifest_sha256']):
        raise ValueError('Frozen annotation/source provenance changed.')
    seed = json.loads(seed_path.read_text(encoding='utf-8'))
    original_rows = {row['id']: row for row in seed['patches']}
    patches = []
    for identifier, sample in store.rows.items():
        state = store.get(identifier)
        if state['status'] == 'rejected' or (state['status'] != 'reviewed' and not include_drafts):
            continue
        if sample['source_metadata'] != original_rows[identifier]:
            raise ValueError('Source coordinates, split, or seed metadata changed.')
        if state['status'] == 'reviewed' and (not state['complete'] or not state['reviewer'].strip()):
            raise ValueError('Incomplete manual review record.')
        labels = decode_runs(state['runs'], state['width'], state['height'])
        positive, negative = label_geometry(labels)
        row = dict(sample['source_metadata'])
        row.update(positive_strokes=positive, negative_polygons=negative,
                   pixel_review={'revision': state['revision'], 'status': state['status'],
                                 'reviewer': state['reviewer'], 'note': state['note'],
                                 'seed_annotation_sha256': store.manifest['seed_annotation_sha256']})
        patches.append(row)
    if not patches:
        raise ValueError('No reviewed vessel crops. Draft export requires explicit --include-drafts research mode.')
    if {row['split'] for row in patches} != {'train', 'val'}:
        raise ValueError('Retain the fixed train/validation source groups; review more crops instead of reassigning them.')
    result = {key: value for key, value in seed.items() if key not in ('patches', 'assistant_visual_review')}
    result.update(patches=patches, annotation_source='Versioned local pixel editor; seed remains disclosed in each review record.',
                  status='draft' if any(r['pixel_review']['status'] != 'reviewed' for r in patches) else 'operator-reviewed',
                  expert_verified=False, independent_test=False, include_drafts=bool(include_drafts),
                  source_manifest_sha256=store.manifest['source_manifest_sha256'],
                  review_note='Operator review status is not a verified expert credential. Unmarked pixels stay unknown.')
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('x', encoding='utf-8') as stream:
        json.dump(result, stream, indent=2, ensure_ascii=False)
    print(json.dumps({'exported_crops': len(patches), 'status': result['status'], 'expert_verified': False}))
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest='action', required=True)
    preparation = actions.add_parser('prepare')
    preparation.add_argument('--manifest', type=Path, required=True)
    preparation.add_argument('--annotations', type=Path, required=True)
    preparation.add_argument('--output', type=Path, required=True)
    exporting = actions.add_parser('export')
    exporting.add_argument('--workspace', type=Path, required=True)
    exporting.add_argument('--output', type=Path, required=True)
    exporting.add_argument('--include-drafts', action='store_true')
    args = parser.parse_args()
    if args.action == 'prepare':
        prepare(args.manifest, args.annotations, args.output)
    else:
        export_annotations(args.workspace, args.output, args.include_drafts)
