"""Compare MediaPipe, full-frame parsing and face-crop parsing against real skin annotations."""
import argparse
import hashlib
import json
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from beautystudio.engines import SkinEngine
from beautystudio.face_parser import FaceParser
from beautystudio.faces import FaceEngine, rasterize_features
from beautystudio.model_store import digest
from beautystudio.skin_detail import FaceSkinEngine
from training.skin_crop_candidate import SkinDetailEngine
from training.data import local_path


def measure(predicted, labels):
    actual = labels == 2
    tp, fp, fn = (int(np.count_nonzero(area)) for area in
                  (predicted & actual, predicted & ~actual, ~predicted & actual))
    size = (max(1, round(labels.shape[1] * min(1., 1024 / max(labels.shape)))),
            max(1, round(labels.shape[0] * min(1., 1024 / max(labels.shape)))))
    boundaries = []
    for mask in (predicted, actual):
        small = cv2.resize(mask.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST)
        boundaries.append(small - cv2.erode(small, np.ones((3, 3), np.uint8)))
    hits = []
    for left, right in ((0, 1), (1, 0)):
        near = cv2.distanceTransform(1 - boundaries[right], cv2.DIST_L2, cv2.DIST_MASK_PRECISE) <= 2
        hits.append(int(np.count_nonzero((boundaries[left] > 0) & near)))
    return {'tp': tp, 'fp': fp, 'fn': fn, 'precision': tp / max(1, tp + fp),
            'recall': tp / max(1, tp + fn), 'iou': tp / max(1, tp + fp + fn),
            'boundary_prediction': int(boundaries[0].sum()), 'boundary_reference': int(boundaries[1].sum()),
            'boundary_prediction_hits': hits[0], 'boundary_reference_hits': hits[1],
            'false_by_class': {str(k): int(np.count_nonzero(predicted & (labels == k)))
                               for k in (0, 1, 3, 4, 5, 6, 7, 8)}}


def summarize(rows, method):
    keys = ('tp', 'fp', 'fn', 'boundary_prediction', 'boundary_reference',
            'boundary_prediction_hits', 'boundary_reference_hits')
    total = {key: sum(row['methods'][method][key] for row in rows) for key in keys}
    total.update(precision=total['tp'] / max(1, total['tp'] + total['fp']),
                 recall=total['tp'] / max(1, total['tp'] + total['fn']),
                 iou=total['tp'] / max(1, total['tp'] + total['fp'] + total['fn']),
                 mean_image_iou=float(np.mean([row['methods'][method]['iou'] for row in rows])))
    precision = total['boundary_prediction_hits'] / max(1, total['boundary_prediction'])
    recall = total['boundary_reference_hits'] / max(1, total['boundary_reference'])
    total['boundary_f1'] = 2 * precision * recall / max(1e-10, precision + recall)
    total['false_by_class'] = {str(k): sum(row['methods'][method]['false_by_class'][str(k)] for row in rows)
                             for k in (0, 1, 3, 4, 5, 6, 7, 8)}
    return total


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('manifest', type=Path)
    parser.add_argument('--model-dir', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--split', choices=['val', 'test'], default='val')
    parser.add_argument('--device', choices=['auto', 'cpu'], default='auto')
    args = parser.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        raise ValueError('Use a new empty output directory.')
    raw = args.manifest.read_bytes()
    manifest = json.loads(raw)
    if not manifest['complete'] or len({row['subject_id'] for row in manifest['samples']}) != len(manifest['samples']):
        raise ValueError('Incomplete data or repeated subjects.')
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / 'manifest-snapshot.json').write_bytes(raw)
    skin, face, parser_model = SkinEngine(), FaceEngine(), FaceParser(args.model_dir, args.device)
    detail = SkinDetailEngine(parser_model, face)
    facial_skin = FaceSkinEngine(parser_model, skin)
    rows = []
    root = args.manifest.resolve().parent
    try:
        for index, item in enumerate(row for row in manifest['samples'] if row['split'] == args.split):
            path, label_path = local_path(root, item['image']), local_path(root, item['annotation'])
            if digest(path) != item['image_sha256'] or digest(label_path) != item['annotation_sha256']:
                raise ValueError('Dataset bytes changed.')
            source, labels = np.array(Image.open(path)), np.array(Image.open(label_path))
            started = time.monotonic()
            base = skin.predict(source, 'face')
            landmarks = face.landmarks(source)
            result = detail.refine(source, base, landmarks=landmarks) if args.split == 'val' else None
            full, _ = facial_skin.predict(source, 'face')
            protected = rasterize_features(labels.shape, landmarks, .015).mask > 0
            probability = {'mediapipe': base, 'full_frame': full}
            if result is not None:
                probability['face_detail'] = result.probability
            masks = {key: (value >= .55) & ~protected for key, value in probability.items()}
            methods = {key: measure(value, labels) for key, value in masks.items()}
            folder = args.output / f'case-{index:03d}'
            folder.mkdir()
            for name, mask in masks.items():
                Image.fromarray(mask.astype(np.uint8) * 255).save(folder / f'{name}.png')
            Image.fromarray((labels == 2).astype(np.uint8) * 255).save(folder / 'reference.png')
            Image.fromarray(protected.astype(np.uint8) * 255).save(folder / 'protected.png')
            thumb = Image.fromarray(source)
            thumb.thumbnail((900, 900))
            thumb.save(folder / 'source-preview.png')
            rows.append({'id': item['id'], 'subject_id': item['subject_id'], 'methods': methods,
                         'detail': result.report if result else None, 'seconds': time.monotonic() - started, 'assets': folder.name})
            (args.output / 'partial.json').write_text(json.dumps(rows, indent=2))
            if index == 0 or (index + 1) % 16 == 0:
                print(json.dumps({'case': index + 1, 'iou': {key: value['iou'] for key, value in methods.items()}}), flush=True)
        report = {'split': args.split, 'samples': len(rows), 'threshold': .55, 'feature_margin': .015,
                  'mediapipe_region': 'face', 'reference_scope': 'Facial skin; neck and hands are not labelled as skin.',
                  'selection_protocol': manifest['protocol'],
                  'manifest_sha256': hashlib.sha256(raw).hexdigest(), 'model_sha256': parser_model.card['sha256'],
                  'device_requested': args.device, 'providers': parser_model.session.get_providers(),
                  'fallback': parser_model.fallback,
                  'summary': {key: summarize(rows, key) for key in probability}, 'per_image': rows,
                  'dataset_attribution': manifest['dataset'],
                  'limitations': ['Small subset of EasyPortrait; see selection_protocol for selection and exclusions.',
                                  'Ground truth contains facial skin only; this does not evaluate body segmentation.',
                                  'Metrics compare binary masks with landmark protection, before feathering.',
                                  'Skin-mask quality is not proof of retouch quality.']}
        (args.output / 'report.json').write_text(json.dumps(report, indent=2))
        print(json.dumps(report['summary']))
    finally:
        skin.close()
        face.close()
        parser_model.close()


if __name__ == '__main__':
    main()
