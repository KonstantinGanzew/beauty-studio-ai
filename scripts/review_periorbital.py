"""Local six-class eye anatomy review; source RGB and gaze are not changed."""
import argparse
import html
import json
from pathlib import Path
import time

import cv2
import numpy as np
from PIL import Image

from beautystudio.face_parser import FaceParser
from beautystudio.faces import FaceEngine
from beautystudio.imaging import as_rgb8, load_rgb
from beautystudio.model_store import digest
from training.periorbital import CLASSES, PeriorbitalCandidate, predict_periorbital_support

COLORS = np.array([[0, 0, 0], [235, 190, 55], [65, 205, 115], [65, 135, 245],
                   [245, 90, 160], [170, 115, 230]], np.uint8)


def write_parts(source, prediction, output):
    records, figures = [], []
    for index, part in enumerate(prediction.parts):
        x0, y0, x1, y1 = part['bounds']
        rgb = as_rgb8(source[y0:y1, x0:x1])
        labels = part['probabilities'].argmax(-1).astype(np.uint8)
        overlay = rgb.copy()
        valid = labels > 0
        overlay[valid] = np.rint(.5 * rgb[valid] + .5 * COLORS[labels[valid]]).astype(np.uint8)
        support = prediction.candidate[y0:y1, x0:x1] > 0
        selected = rgb.copy()
        selected[support] = [230, 80, 210]
        for suffix, data in (('source', rgb), ('classes', overlay), ('support', selected), ('labels', labels)):
            Image.fromarray(data).save(output / f'eye-{index:02d}-{suffix}.png')
        np.savez_compressed(output / f'eye-{index:02d}-probabilities.npz', probabilities=part['probabilities'])
        records.append({'face_index': part['face_index'], 'side': part['side'], 'bounds': list(part['bounds']),
                        'class_pixels': dict(zip(CLASSES, np.bincount(labels.ravel(), minlength=6).tolist())),
                        'candidate_pixels': int(support.sum())})
        figures.append(f'<figure><figcaption>Область {index + 1}: исходник / классы / предложение</figcaption>'
                       f'<img src="eye-{index:02d}-source.png" alt="Исходник">'
                       f'<img src="eye-{index:02d}-classes.png" alt="Шесть нейросетевых классов">'
                       f'<img src="eye-{index:02d}-support.png" alt="Кандидат маски склеры"></figure>')
    return records, ''.join(figures)


def write_html(output, figures, detail=''):
    (output / 'index.html').write_text('''<!doctype html><html lang="ru"><meta charset="utf-8">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src 'self'; style-src 'unsafe-inline'">
<title>Eyes · анатомические классы</title><style>
body{background:#16191f;color:#eee;font:16px/1.5 system-ui;margin:30px}main{max-width:1600px;margin:auto}
figure{margin:24px 0}img{width:32%;height:auto;margin-right:1%;image-rendering:auto}a{color:#8ed8eb}
code{overflow-wrap:anywhere}figcaption{margin-bottom:8px}
</style><main><h1>Eyes · анатомические классы</h1>
<p>Зелёный: склера; синий: радужка; розовый: слёзное мясцо; фиолетовый: веко; жёлтый: бровь.
На третьем изображении розовым показано консервативное предложение после исключений.
Это исследовательский анализ: сосуды не обнаруживаются и RGB не исправляется.
Нейросетевые классы не являются экспертной разметкой.</p>'''
        + '<p>' + html.escape(detail) + '</p>' + figures
        + '<p><a href="report.json">Численный отчёт</a></p></main>', encoding='utf-8')


def semantic_probability(parser, source):
    probabilities = parser.probabilities(source)
    return cv2.resize(probabilities[..., 4] + probabilities[..., 5], source.shape[1::-1],
                      interpolation=cv2.INTER_LINEAR)


def review(args):
    if args.output.exists():
        raise ValueError('Use a new review directory.')
    checksum = digest(args.input)
    source, _ = load_rgb(args.input)
    faces = FaceEngine()
    model = PeriorbitalCandidate(args.model_dir, args.device)
    parser = FaceParser(args.face_parser, args.device) if args.face_parser else None
    started = time.perf_counter()
    try:
        landmarks = faces.landmarks(source)
        eye = semantic_probability(parser, source) if parser else None
        prediction = predict_periorbital_support(source, landmarks, model, semantic_eye=eye)
        seconds = time.perf_counter() - started
        if digest(args.input) != checksum:
            raise ValueError('Source file changed during analysis.')
        args.output.mkdir(parents=True)
        records, figures = write_parts(source, prediction, args.output)
        Image.fromarray(prediction.candidate).save(args.output / 'candidate-support.png')
        Image.fromarray(prediction.protected).save(args.output / 'protected.png')
        report = {'protocol': 'nahass-periorbital-review-v1', 'source_sha256': checksum,
                  'source_unchanged': True, 'rgb_processing_performed': False,
                  'width': source.shape[1], 'height': source.shape[0], 'bit_depth': source.dtype.itemsize * 8,
                  'detected_faces': len(landmarks), 'regions': records,
                  'candidate_pixels': int((prediction.candidate > 0).sum()),
                  'protected_overlap': int(((prediction.candidate > 0) & (prediction.protected > 0)).sum()),
                  'semantic_eye_gate': .95 if parser else None,
                  'semantic_eye_sha256': parser.card['sha256'] if parser else None,
                  'model_sha256': model.card['sha256'], 'providers': model.session.get_providers(),
                  'fallback': model.fallback, 'seconds_excluding_load_save': seconds,
                  'sclera_ground_truth_available': False, 'vessel_detection': False,
                  'professional_quality_evaluated': False, 'production_enabled': False}
        (args.output / 'report.json').write_text(json.dumps(report, indent=2, allow_nan=False), encoding='utf-8')
        write_html(args.output, figures, f"Областей: {len(records)}; пикселей предложения: {report['candidate_pixels']}.")
        print(json.dumps({key: report[key] for key in ('detected_faces', 'candidate_pixels', 'protected_overlap',
                                                      'source_unchanged', 'seconds_excluding_load_save')}))
        return report
    finally:
        faces.close()
        model.close()
        if parser:
            parser.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--model-dir', type=Path, required=True)
    parser.add_argument('--face-parser', type=Path)
    parser.add_argument('--device', choices=['auto', 'cpu'], default='auto')
    review(parser.parse_args())
