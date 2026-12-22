"""Run pinned full-frame neural semantics against a fixed sparse Heal experiment."""
import argparse
import json
from pathlib import Path
import time

import cv2
import numpy as np
from PIL import Image, ImageDraw

from beautystudio.engines import SkinEngine
from beautystudio.face_parser import FaceParser
from beautystudio.model_store import ROOT, digest
from training.data import read_rgb
from training.hair_analysis import HairProbability
from training.partial_skin import load
from training.skin_semantics import VARIANTS, native_crop, restrictions
from training.train_partial_skin import metrics, pilot_gates


def aggregate(rows, variant):
    entries = [row['metrics'][variant] for row in rows]
    result = {key: sum(row[key] for row in entries) for key in
              ('candidate_pixels', 'retained_pixels', 'unknown_pixels', 'true_positive', 'false_positive')}
    result['candidate_recall'] = result['true_positive'] / result['candidate_pixels']
    result['retained_false_positive_rate'] = result['false_positive'] / result['retained_pixels']
    return result


def overlay(rgb, selected, color):
    result = rgb.copy()
    result[selected] = np.rint(.55 * rgb[selected] + .45 * np.array(color)).astype(np.uint8)
    return result


def comparison(rgb, labels, maps, masks, destination):
    draft = overlay(overlay(rgb, labels == 0, [0, 240, 220]), labels == 1, [255, 65, 75])
    panels = [('Original', rgb), ('Draft: candidate / retain', draft)]
    panels.extend((name, np.repeat(np.rint(value[..., None] * 255).astype(np.uint8), 3, axis=2))
                  for name, value in maps.items())
    panels.extend((name, overlay(rgb, masks[name], [255, 65, 75])) for name in VARIANTS)
    canvas = Image.new('RGB', (384 * 4, 420 * 3), '#20252b')
    draw = ImageDraw.Draw(canvas)
    for index, (title, pixels) in enumerate(panels):
        x, y = index % 4 * 384, index // 4 * 420
        draw.text((x + 10, y + 10), title, fill='white')
        canvas.paste(Image.fromarray(pixels), (x, y + 36))
    canvas.save(destination)


def evaluate(plan_path, output):
    plan = json.loads(plan_path.read_text(encoding='utf-8'))
    if (plan['protocol'] != 'scin-semantic-restrictions-v1' or tuple(plan['variants']) != VARIANTS
            or (plan['detector_threshold'], plan['skin_threshold'], plan['hair_exclusion_threshold']) != (.5, .55, .5)
            or plan['device'] != 'cpu'):
        raise ValueError('Unexpected frozen protocol.')
    for collection in ('code_sha256', 'assets_sha256'):
        for name, checksum in plan[collection].items():
            if digest(ROOT / name) != checksum:
                raise ValueError('Frozen asset changed: ' + name)
    source_path = ROOT / plan['source_report']
    manifest_path = ROOT / plan['manifest']
    if digest(source_path) != plan['source_report_sha256'] or digest(manifest_path) != plan['manifest_sha256']:
        raise ValueError('Changed source experiment or data manifest.')
    previous = json.loads(source_path.read_text(encoding='utf-8'))
    _, samples = load(manifest_path, allow_drafts=True)
    if len(samples) != 20 or sum(row['split'] == 'validation' for row, _, _ in samples) != 3:
        raise ValueError('Unexpected development data.')
    output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    skin = SkinEngine()
    parser = FaceParser(ROOT / 'models/face_parser', 'cpu')
    hair = HairProbability(ROOT / plan['hair_model'])
    rows = []
    try:
        for row, rgb, labels in samples:
            source = ROOT / row['source_image']
            if digest(source) != row['source_image_sha256']:
                raise ValueError('Source photograph changed.')
            full = read_rgb(source)
            np.testing.assert_array_equal(native_crop(full, row['origin_xy'], row['size']), rgb)
            name = row['id'] + '-selected.npy'
            score_path = source_path.parent / name
            if digest(score_path) != previous['files_sha256'][name]:
                raise ValueError('Saved detector scores changed.')
            scores = np.load(score_path, allow_pickle=False)
            old = next(item for item in previous['rows'] if item['id'] == row['id'])
            assert metrics(scores, labels) == old['selected']
            begin = time.monotonic()
            maps = {'skin': skin.predict(full, 'both'), 'body': skin.predict(full, 'body'),
                    'face': cv2.resize(parser.probabilities(full)[..., 1], full.shape[1::-1], interpolation=cv2.INTER_LINEAR)}
            hair_small = hair.predict(full)
            maps['hair'] = np.array(Image.fromarray(hair_small).resize(full.shape[1::-1], Image.Resampling.BILINEAR))
            maps = {key: native_crop(value, row['origin_xy'], row['size']) for key, value in maps.items()}
            seconds = time.monotonic() - begin
            masks = restrictions(scores, **maps)
            assert all(not (mask & ~masks['detector']).any() for mask in masks.values())
            destination = output / (row['id'] + '-maps.npz')
            np.savez_compressed(destination, **maps)
            record = {'id': row['id'], 'split': row['split'], 'source_image_sha256': digest(source),
                      'source_shape': list(full.shape), 'origin_xy': row['origin_xy'], 'seconds': seconds,
                      'maps_file': destination.name, 'maps_sha256': digest(destination),
                      'metrics': {key: metrics(value, labels) for key, value in masks.items()},
                      'removed': {key: {'candidate_pixels': int(np.sum(masks['detector'] & ~value & (labels == 1))),
                                        'retained_pixels': int(np.sum(masks['detector'] & ~value & (labels == 0)))}
                                  for key, value in masks.items()},
                      'semantic_ranges': {key: [float(value.min()), float(value.max())] for key, value in maps.items()}}
            if row['split'] == 'validation':
                picture = output / (row['id'] + '-comparison.png')
                comparison(rgb, labels, maps, masks, picture)
                record.update(comparison=picture.name, comparison_sha256=digest(picture))
            rows.append(record)
            print(json.dumps({'id': row['id'], 'split': row['split'], 'seconds': seconds,
                              'removed': record['removed']}), flush=True)
    finally:
        skin.close()
        parser.close()
        hair.close()
    aggregates = {split: {name: aggregate([row for row in rows if row['split'] == split], name)
                         for name in VARIANTS} for split in ('train', 'validation')}
    validation = [row for row in rows if row['split'] == 'validation']
    gates = {name: pilot_gates(previous['history'][0]['validation'], aggregates['validation'][name],
                              [row['metrics'][name] for row in validation], plan['gates']) for name in VARIANTS}
    report = {'completed': True, 'plan': plan, 'plan_sha256': digest(plan_path), 'rows': rows,
              'aggregates': aggregates, 'pilot_gates': gates, 'seconds': time.monotonic() - started,
              'providers': {'skin': 'MediaPipe CPU', 'hair': 'MediaPipe CPU', 'face': 'ONNX CPUExecutionProvider'},
              'no_variant_increases_detector_recall': all(aggregates['validation'][name]['candidate_recall'] <=
                                                          aggregates['validation']['detector']['candidate_recall'] for name in VARIANTS),
              'expert_verified': False, 'independent_test': False, 'production_enabled': False,
              'reserved_test_pixels_read': False, 'new_training': False,
              'files_sha256': {path.name: digest(path) for path in output.iterdir() if path.is_file()}}
    with (output / 'report.json').open('x', encoding='utf-8') as stream:
        json.dump(report, stream, indent=2)
    print(json.dumps({'completed': True, 'validation': aggregates['validation'], 'gates': gates,
                      'seconds': report['seconds']}), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    evaluate(args.plan, args.output)
