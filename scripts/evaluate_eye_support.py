"""Validation-only eye-opening evaluation; no unsupported sclera/vessel quality claim."""
import argparse
import json
from pathlib import Path
import shutil
import time

import cv2
import numpy as np
from PIL import Image

from beautystudio.face_parser import FaceParser
from beautystudio.faces import FaceEngine
from beautystudio.model_store import digest
from training.data import local_path
from training.eye_candidate import EyeCandidate
from training.eye_support import predict_eye_support
from scripts.review_eye_segmentation import save_regions

VARIANTS = [('pair-rgb', 'pair', False), ('pair-gray', 'pair', True),
            ('single-rgb', 'single', False), ('single-gray', 'single', True)]
THRESHOLDS = (.5, .9, .95, .99)


def counts(mask, labels):
    reference = (labels == 5) | (labels == 6)
    return {'tp': int((mask & reference).sum()), 'fp': int((mask & ~reference).sum()),
            'fn': int((~mask & reference).sum()), 'skin_false_pixels': int((mask & (labels == 2)).sum())}


def aggregate(records):
    values = {key: sum(row[key] for row in records) for key in ('tp', 'fp', 'fn', 'skin_false_pixels')}
    tp, fp, fn = (values[key] for key in ('tp', 'fp', 'fn'))
    return {**values, 'precision': tp / max(1, tp + fp), 'recall': tp / max(1, tp + fn),
            'iou': tp / max(1, tp + fp + fn)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('manifest', type=Path)
    parser.add_argument('--opening-model', type=Path, required=True)
    parser.add_argument('--iris-model', type=Path, required=True)
    parser.add_argument('--face-parser', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', choices=['auto', 'cpu'], default='auto')
    parser.add_argument('--semantic-gate', action='store_true', help='Intersect candidate support with EasyPortrait eye probability >=0.95.')
    args = parser.parse_args()
    data = json.loads(args.manifest.read_text(encoding='utf-8'))
    rows = [row for row in data['samples'] if row['split'] == 'val']
    if len(rows) != 32 or len({row['subject_id'] for row in data['samples']}) != len(data['samples']):
        raise ValueError('Expected the complete, subject-disjoint 32-image validation set.')
    if args.output.exists():
        raise ValueError('Use a new validation directory.')
    args.output.mkdir(parents=True)
    shutil.copyfile(args.manifest, args.output / 'manifest-snapshot.json')
    for name in ('EasyPortrait-en.pdf', 'EasyPortrait-ru.pdf'):
        shutil.copyfile(Path('licenses') / name, args.output / name)
    faces = FaceEngine()
    opening, iris = EyeCandidate(args.opening_model, args.device), EyeCandidate(args.iris_model, args.device)
    baseline = FaceParser(args.face_parser, args.device)
    root = args.manifest.resolve().parent
    all_records, figures = [], []
    try:
        for index, row in enumerate(rows):
            image_path, label_path = local_path(root, row['image']), local_path(root, row['annotation'])
            if digest(image_path) != row['image_sha256'] or digest(label_path) != row['annotation_sha256']:
                raise ValueError('Validation data checksum mismatch.')
            with Image.open(image_path) as image:
                source = np.array(image.convert('RGB'))
            with Image.open(label_path) as image:
                labels = np.array(image)
            if labels.shape != source.shape[:2]:
                raise ValueError('Validation image and labels must align.')
            started = time.perf_counter()
            landmarks = faces.landmarks(source)
            probabilities = baseline.probabilities(source)
            eye = probabilities[..., 4] + probabilities[..., 5]
            eye = cv2.resize(eye, source.shape[1::-1], interpolation=cv2.INTER_LINEAR)
            variants = {}
            for name, context, grayscale in VARIANTS:
                prediction = predict_eye_support(source, landmarks, opening, iris, context, grayscale,
                                                 semantic_eye=eye if args.semantic_gate else None)
                variants[name] = {
                    'opening': {str(t): counts(prediction.opening >= t, labels) for t in THRESHOLDS},
                    'candidate_inside_whole_eye_only': counts(prediction.candidate > 0, labels),
                    'candidate_pixels': int((prediction.candidate > 0).sum()), 'regions': len(prediction.regions),
                    'protected_overlap': int(((prediction.candidate > 0) & (prediction.protected > 0)).sum()),
                }
                if index < 8 and name == 'pair-rgb':
                    folder = args.output / f'case-{index:02d}'
                    folder.mkdir()
                    local_figures = save_regions(source, prediction, folder)
                    figures.append(f'<section><h2>Пример {index + 1}</h2>' + local_figures.replace('src="region-', f'src="case-{index:02d}/region-') + '</section>')
                del prediction
            variants['easyportrait-full-frame'] = {'opening': {str(t): counts(eye >= t, labels) for t in THRESHOLDS}}
            record = {'id': row['id'], 'faces': len(landmarks), 'seconds': time.perf_counter() - started, 'variants': variants}
            all_records.append(record)
            (args.output / 'partial.json').write_text(json.dumps(all_records, indent=2), encoding='utf-8')
            print(json.dumps({'completed': index + 1, 'total': len(rows), 'faces': len(landmarks),
                              'pair_rgb_candidate_pixels': variants['pair-rgb']['candidate_pixels']}), flush=True)
        summary = {}
        for name in (*[row[0] for row in VARIANTS], 'easyportrait-full-frame'):
            selected = [row['variants'][name] for row in all_records]
            summary[name] = {'opening': {str(t): aggregate([row['opening'][str(t)] for row in selected]) for t in THRESHOLDS}}
            if name != 'easyportrait-full-frame':
                summary[name]['candidate_inside_whole_eye_only'] = aggregate([row['candidate_inside_whole_eye_only'] for row in selected])
                summary[name]['candidate_pixels'] = sum(row['candidate_pixels'] for row in selected)
                summary[name]['images_with_candidate'] = sum(row['candidate_pixels'] > 0 for row in selected)
                summary[name]['protected_overlap'] = sum(row['protected_overlap'] for row in selected)
        report = {'protocol': 'eye-opening-validation-v2' if args.semantic_gate else 'eye-opening-validation-v1',
                  'semantic_eye_gate_threshold': .95 if args.semantic_gate else None,
                  'split': 'validation', 'images': len(rows),
                  'manifest_sha256': digest(args.manifest), 'dataset_attribution': data['dataset'],
                  'summary': summary, 'per_image': all_records,
                  'models': {model.kind: model.card['sha256'] for model in (opening, iris)},
                  'baseline_sha256': baseline.card['sha256'], 'production_enabled': False,
                  'sclera_ground_truth_available': False, 'vessel_ground_truth_available': False,
                  'test_inference_used': False, 'professional_quality_evaluated': False,
                  'limitations': ['Validation comparisons are model selection, not an independent test.',
                                  'Dataset whole-eye labels cannot measure iris/sclera separation or vessel detection.',
                                  'Pretrained model authors show infrared eye imagery; transfer to RGB is not guaranteed.',
                                  'Eye proposal masks do not retouch or replace image pixels.']}
        (args.output / 'report.json').write_text(json.dumps(report, indent=2, allow_nan=False), encoding='utf-8')
        (args.output / 'index.html').write_text('''<!doctype html><html lang="ru"><meta charset="utf-8">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src 'self'; style-src 'unsafe-inline'">
<title>Eyes · validation</title><style>body{background:#16191f;color:#eee;font:16px/1.5 system-ui;margin:30px}
main{max-width:1400px;margin:auto}figure{margin:20px 0}img{width:48%;height:auto;margin-right:1%}a{color:#8ed8eb}</style>
<main><h1>Eyes · проверочные портреты</h1><p>Зелёный: область глаза; синий: возможная радужка;
фиолетовый: кандидат белка после исключений. Сосуды не обнаруживаются и не удаляются.
Разметка оценивает только глаз целиком. Подсказки не являются точной разметкой склеры.</p>'''
            + ''.join(figures) + '<p><a href="report.json">Измерения</a> · <a href="EasyPortrait-en.pdf">Лицензия</a></p></main>', encoding='utf-8')
        print(json.dumps({'completed': len(rows), 'candidate_variants': len(VARIANTS), 'test_used': False}))
    finally:
        faces.close()
        opening.close()
        iris.close()
        baseline.close()


if __name__ == '__main__':
    main()
