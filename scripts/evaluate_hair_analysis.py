"""Evaluate coarse person containment; EasyPortrait does not label individual hair."""
import argparse
import json
from pathlib import Path
import shutil
import time

import numpy as np
from PIL import Image

from beautystudio.model_store import ROOT, digest
from training.data import local_path
from training.hair_analysis import HAIR_SHA256, MODNET_SHA256, HairProbability, PortraitMatte
from scripts.review_hair_analysis import hair_bounds, native_map, write_view

CLASS_NAMES = ['background', 'person_other', 'facial_skin', 'brow_left', 'brow_right', 'eye_left', 'eye_right', 'lips', 'teeth']


def binary_counts(selected, target):
    tp, fp, fn = int((selected & target).sum()), int((selected & ~target).sum()), int((~selected & target).sum())
    return {'tp': tp, 'fp': fp, 'fn': fn}


def evaluate(args):
    manifest = json.loads(args.manifest.read_text(encoding='utf-8'))
    rows = [row for row in manifest['samples'] if row['split'] == 'val']
    if len(rows) != 32 or len({r['subject_id'] for r in manifest['samples']}) != len(manifest['samples']):
        raise ValueError('Expected the fixed complete 32-image validation set.')
    args.output.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(args.manifest, args.output / 'manifest-snapshot.json')
    for name in ('EasyPortrait-en.pdf', 'EasyPortrait-ru.pdf'):
        shutil.copyfile(ROOT / 'licenses' / name, args.output / name)
    sources = ('training/hair_analysis.py', 'scripts/review_hair_analysis.py', 'scripts/evaluate_hair_analysis.py')
    source_hashes = {name: digest(ROOT / name) for name in sources}
    for name in sources:
        target = args.output / 'source-snapshot' / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, target)
    matte_model = PortraitMatte(args.model_dir / 'model.onnx', args.device)
    hair_model = HairProbability(args.model_dir / 'hair_segmenter.tflite')
    records, figures = [], []
    try:
        for index, row in enumerate(rows):
            image_path = local_path(args.manifest.resolve().parent, row['image'])
            label_path = local_path(args.manifest.resolve().parent, row['annotation'])
            if digest(image_path) != row['image_sha256'] or digest(label_path) != row['annotation_sha256']:
                raise ValueError('Validation photograph or label checksum mismatch.')
            with Image.open(image_path) as image:
                source = np.array(image.convert('RGB'))
            with Image.open(label_path) as image:
                labels = np.array(image)
            if labels.shape != source.shape[:2] or labels.max() > 8:
                raise ValueError('Unexpected semantic label dimensions/classes.')
            started = time.perf_counter()
            alpha_low, hair_low = matte_model.predict(source), hair_model.predict(source)
            alpha, hair = native_map(alpha_low, labels.shape), native_map(hair_low, labels.shape)
            region = hair_bounds(hair_low, labels.shape, alpha_low)
            raw, contained = hair >= .5, (hair >= .5) & (alpha >= .95)
            record = {'subject_id': row['subject_id'], 'image_sha256': row['image_sha256'],
                      'annotation_sha256': row['annotation_sha256'], 'seconds': time.perf_counter() - started,
                      'person_alpha_05': binary_counts(alpha >= .5, labels != 0),
                      'person_alpha_095': binary_counts(alpha >= .95, labels != 0),
                      'hair_05_pixels_by_semantic_class': dict(zip(CLASS_NAMES, np.bincount(labels[raw], minlength=9).tolist())),
                      'contained_hair_pixels_by_semantic_class': dict(zip(CLASS_NAMES, np.bincount(labels[contained], minlength=9).tolist())),
                      'detail_region': region}
            records.append(record)
            if index < 8:
                folder = args.output / f'case-{index:02d}'
                folder.mkdir()
                figure = write_view(source, alpha_low, hair_low, folder, 'analysis')
                figures.append(figure.replace('src="', f'src="case-{index:02d}/'))
                (folder / 'report.json').write_text(json.dumps(record, indent=2), encoding='utf-8')
            print(json.dumps({'processed': index + 1, 'of': len(rows)}), flush=True)
        aggregate = {}
        for field in ('person_alpha_05', 'person_alpha_095'):
            value = {key: sum(r[field][key] for r in records) for key in ('tp', 'fp', 'fn')}
            value['iou_against_binary_person_annotation'] = value['tp'] / max(1, value['tp'] + value['fp'] + value['fn'])
            aggregate[field] = value
        for field in ('hair_05_pixels_by_semantic_class', 'contained_hair_pixels_by_semantic_class'):
            aggregate[field] = {key: sum(r[field][key] for r in records) for key in CLASS_NAMES}
        if source_hashes != {name: digest(ROOT / name) for name in sources}:
            raise ValueError('Evaluation sources changed during this run.')
        report = {'protocol': 'hair-coarse-person-containment-v1', 'cases': len(records), 'split': 'val',
                  'manifest_sha256': digest(args.manifest), 'modnet_sha256': MODNET_SHA256, 'hair_sha256': HAIR_SHA256,
                  'source_hashes_at_run': source_hashes, 'aggregates': aggregate, 'per_image': records,
                  'detail_regions_found': sum(r['detail_region'] is not None for r in records),
                  'training_performed': False, 'independent_test_performed': False, 'test_split_read': False,
                  'hair_ground_truth_available': False, 'alpha_ground_truth_available': False,
                  'stray_hair_detection': False, 'rgb_processing_performed': False, 'production_enabled': False,
                  'limitations': 'Reused EasyPortrait validation set supplies semantic person/face labels, not alpha or hair strands. '
                  'Hair overlap counts are semantic discrepancies, not measured hair precision. '
                  'Outside-person pixels may include strands omitted by coarse annotation. No retouch-quality claim.'}
        (args.output / 'report.json').write_text(json.dumps(report, indent=2, allow_nan=False), encoding='utf-8')
        (args.output / 'index.html').write_text('''<!doctype html><html lang="ru"><meta charset="utf-8">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src 'self'; style-src 'unsafe-inline'">
<title>Stray Hairs · 32 validation-портрета</title><style>body{background:#16191f;color:#eee;font:16px/1.5 system-ui;margin:28px}
img{width:32%;margin-right:1%;vertical-align:top}figure{margin:28px 0}a{color:#8ed8eb}</style>
<h1>Stray Hairs · проверка на 32 портретах</h1><p>Показаны первые восемь случаев: исходник / прозрачность человека / вероятность волос.
EasyPortrait содержит области человека и лица, но не эталоны прозрачности или отдельных волос. Метрики отчёта не являются точностью волос и не оценивают удаление прядей.
Повторно используется validation; test не читается. RGB не изменяется.</p>
<p>Фотографии и разметка: Alexander Kapitanov, Karina Kvanchiani и соавторы, EasyPortrait.
<a href="EasyPortrait-en.pdf">Условия использования</a> · <a href="EasyPortrait-ru.pdf">Русская версия</a>.</p>'''
            + ''.join(figures) + '<p><a href="report.json">Полный численный отчёт</a></p>', encoding='utf-8')
        print(json.dumps({'completed': len(records), 'aggregates': aggregate, 'production_enabled': False}))
        return report
    finally:
        matte_model.close()
        hair_model.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--model-dir', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', choices=['auto', 'cpu'], default='auto')
    args = parser.parse_args()
    evaluate(args)
