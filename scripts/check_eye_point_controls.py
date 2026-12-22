"""Check frozen assistant-labelled eye points; never claim an expert segmentation benchmark."""
import argparse
import html
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from beautystudio.model_store import digest
from training.periorbital import CLASSES


def check(controls, reviews, output):
    annotation = json.loads(controls.read_text(encoding='utf-8'))
    if (annotation.get('format_version') != 1 or annotation.get('expert_verified') is not False
            or annotation.get('independent_test') is not False or annotation.get('training_use') is not False):
        raise ValueError('These controls must retain their non-expert engineering scope.')
    available = {}
    for directory in reviews:
        report = json.loads((directory / 'report.json').read_text(encoding='utf-8'))
        if report['protocol'] != 'nahass-periorbital-review-v1' or report['source_unchanged'] is not True:
            raise ValueError('Expected an unchanged-source periorbital review.')
        available[report['source_sha256']] = (directory, report)
    if len({case['source_sha256'] for case in annotation['cases']}) != annotation['unique_portraits']:
        raise ValueError('Unique portrait count mismatch.')
    model_hashes = {report['model_sha256'] for _, report in available.values()}
    if len(model_hashes) != 1:
        raise ValueError('Control reviews must use the same model.')
    records, figures, crops = [], [], []
    for case_index, case in enumerate(annotation['cases']):
        directory, report = available[case['source_sha256']]
        matches = [(index, row) for index, row in enumerate(report['regions']) if row['bounds'] == case['bounds']]
        if len(matches) != 1:
            raise ValueError('Control crop coordinates do not match the reviewed prediction.')
        index, region = matches[0]
        path = directory / f'eye-{index:02d}-source.png'
        if digest(path) != case['crop_sha256']:
            raise ValueError('Control crop checksum mismatch.')
        with Image.open(path) as image:
            crop = image.convert('RGB')
        with np.load(directory / f'eye-{index:02d}-probabilities.npz', allow_pickle=False) as archive:
            probabilities = archive['probabilities']
        if (probabilities.shape != (crop.height, crop.width, 6) or not np.isfinite(probabilities).all()
                or probabilities.min() < 0 or probabilities.max() > 1
                or np.abs(probabilities.sum(-1) - 1).max() > 1e-4):
            raise ValueError('Invalid periorbital probability artifact.')
        with Image.open(directory / 'candidate-support.png') as image:
            support = np.array(image.crop(tuple(region['bounds'])))
        draw = ImageDraw.Draw(crop)
        local_rows = []
        used = set()
        for point_index, point in enumerate(case['points']):
            x, y = point['xy']
            expected = point['expected_class']
            if (not isinstance(x, int) or not isinstance(y, int) or not 0 <= x < crop.width or not 0 <= y < crop.height
                    or (x, y) in used or expected not in ('background', 'iris', 'sclera')):
                raise ValueError('Invalid or duplicate control point.')
            used.add((x, y))
            values = probabilities[y, x]
            actual = CLASSES[int(values.argmax())]
            record = {'case': case_index, 'point': point_index, 'xy': [x, y], 'expected': expected,
                      'predicted': actual, 'expected_probability': float(values[CLASSES.index(expected)]),
                      'argmax_matches': actual == expected, 'candidate_selected': bool(support[y, x] > 0)}
            records.append(record)
            draw.ellipse((x - 3, y - 3, x + 3, y + 3), outline='white', width=1)
            draw.text((x + 4, y - 9), str(point_index + 1), fill='white', stroke_width=1, stroke_fill='black')
            local_rows.append(f'<tr><td>{point_index + 1}</td><td>{html.escape(expected)}</td>'
                              f'<td>{html.escape(actual)}</td><td>{record["expected_probability"]:.4f}</td>'
                              f'<td>{record["candidate_selected"]}</td></tr>')
        crops.append(crop)
        figures.append(f'<section><h2>Область {case_index + 1}</h2><img src="points-{case_index:02d}.png" '
                       'alt="Зафиксированные контрольные точки"><table><tr><th>Точка</th><th>Разметка ассистента</th>'
                       '<th>Предсказание</th><th>P указанного класса</th><th>В предложении</th></tr>'
                       + ''.join(local_rows) + '</table></section>')
    output.mkdir(parents=True, exist_ok=False)
    for index, crop in enumerate(crops):
        crop.save(output / f'points-{index:02d}.png')
    report = {'protocol': 'assistant-eye-point-controls-v1', 'controls_sha256': digest(controls),
              'model_sha256': next(iter(model_hashes)),
              'annotator': annotation['annotation_source'], 'unique_portraits': annotation['unique_portraits'],
              'points': len(records), 'argmax_matches': sum(row['argmax_matches'] for row in records),
              'selected_non_sclera_points': sum(row['candidate_selected'] and row['expected'] != 'sclera' for row in records),
              'selected_sclera_points': sum(row['candidate_selected'] and row['expected'] == 'sclera' for row in records),
              'expert_verified': False, 'independent_test': False, 'sclera_segmentation_accuracy_measured': False,
              'training_performed': False, 'production_enabled': False, 'per_point': records}
    (output / 'report.json').write_text(json.dumps(report, indent=2, allow_nan=False), encoding='utf-8')
    (output / 'index.html').write_text('''<!doctype html><html lang="ru"><meta charset="utf-8">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src 'self'; style-src 'unsafe-inline'">
<title>Eyes · контрольные точки</title><style>body{background:#16191f;color:#eee;font:16px/1.5 system-ui;margin:30px}
section{margin:30px 0}td,th{padding:5px 12px;border:1px solid #555}table{border-collapse:collapse}a{color:#8ed8eb}</style>
<h1>Eyes · контрольные точки</h1><p>Разметка сделана ассистентом по изображению; один результат модели был виден ранее.
Это не слепое исследование, не экспертный эталон и не измерение точности полной сегментации.</p>'''
        + f'<p>Точек: {len(records)}; областей: {len(crops)}; разных портретов: {annotation["unique_portraits"]}.</p>'
        + ''.join(figures) + '<p><a href="report.json">Численный отчёт</a></p>', encoding='utf-8')
    print(json.dumps({key: report[key] for key in ('points', 'argmax_matches', 'selected_non_sclera_points', 'selected_sclera_points')}))
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--controls', type=Path, required=True)
    parser.add_argument('--reviews', type=Path, nargs='+', required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    check(args.controls, args.reviews, args.output)
