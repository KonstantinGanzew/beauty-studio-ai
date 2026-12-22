"""Review neural eye-opening / iris masks locally; no vessel removal or image correction."""
import argparse
import json
from pathlib import Path
import time

import cv2
import numpy as np
from PIL import Image

from beautystudio.faces import FaceEngine
from beautystudio.face_parser import FaceParser
from beautystudio.imaging import as_rgb8, load_rgb
from beautystudio.model_store import digest
from training.eye_candidate import EyeCandidate
from training.eye_support import predict_eye_support


def save_regions(source, prediction, directory):
    records = []
    for index, row in enumerate(prediction.regions):
        x0, y0, x1, y1 = row['bounds']
        area = np.s_[y0:y1, x0:x1]
        rgb = as_rgb8(source[area])
        overlay = rgb.copy()
        overlay[prediction.opening[area] >= .95] = [65, 200, 95]
        overlay[prediction.iris[area] >= .05] = [75, 120, 240]
        overlay[prediction.candidate[area] > 0] = [230, 80, 210]
        # These are analysis overlays only; original source bytes are unchanged.
        for suffix, data in (('source', rgb), ('overlay', overlay)):
            path = directory / f'region-{index:02d}-{suffix}.png'
            Image.fromarray(data).save(path)
        records.append(f'<figure><figcaption>Область {index + 1}</figcaption>'
                       f'<img src="region-{index:02d}-source.png" alt="Исходная область">'
                       f'<img src="region-{index:02d}-overlay.png" alt="Нейросетевые маски"></figure>')
    return ''.join(records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--opening-model', type=Path, required=True)
    parser.add_argument('--iris-model', type=Path, required=True)
    parser.add_argument('--context', choices=['pair', 'single'], default='pair')
    parser.add_argument('--grayscale', action='store_true')
    parser.add_argument('--device', choices=['auto', 'cpu'], default='auto')
    parser.add_argument('--face-parser', type=Path, help='Optional semantic eye gate at probability >=0.95.')
    args = parser.parse_args()
    if args.output.exists():
        raise ValueError('Use a new review directory.')
    checksum = digest(args.input)
    source, _ = load_rgb(args.input)
    faces = FaceEngine()
    opening, iris = EyeCandidate(args.opening_model, args.device), EyeCandidate(args.iris_model, args.device)
    semantic = FaceParser(args.face_parser, args.device) if args.face_parser else None
    started = time.perf_counter()
    try:
        landmarks = faces.landmarks(source)
        semantic_eye = None
        if semantic:
            probabilities = semantic.probabilities(source)
            semantic_eye = cv2.resize(probabilities[..., 4] + probabilities[..., 5], source.shape[1::-1],
                                      interpolation=cv2.INTER_LINEAR)
        prediction = predict_eye_support(source, landmarks, opening, iris, args.context, args.grayscale,
                                         semantic_eye=semantic_eye)
        seconds = time.perf_counter() - started
        if digest(args.input) != checksum:
            raise ValueError('Source file changed during review.')
        args.output.mkdir(parents=True)
        figures = save_regions(source, prediction, args.output)
        Image.fromarray(prediction.candidate).save(args.output / 'candidate-support.png')
        Image.fromarray(prediction.protected).save(args.output / 'protected.png')
        np.savez_compressed(args.output / 'probabilities.npz', opening=prediction.opening, iris=prediction.iris)
        report = {'source_sha256': checksum, 'source_unchanged': True, 'rgb_processing_performed': False,
                  'detected_faces': len(landmarks), 'regions': prediction.regions,
                  'width': source.shape[1], 'height': source.shape[0], 'bit_depth': source.dtype.itemsize * 8,
                  'context': args.context, 'grayscale_analysis_input': args.grayscale,
                  'semantic_eye_gate_threshold': .95 if semantic else None,
                  'semantic_eye_model_sha256': semantic.card['sha256'] if semantic else None,
                  'opening_threshold': .95, 'iris_exclusion_threshold': .05,
                  'candidate_pixels': int((prediction.candidate > 0).sum()), 'seconds_excluding_load_save': seconds,
                  'models': {model.kind: {'sha256': model.card['sha256'], 'providers': model.session.get_providers(),
                                         'fallback': model.fallback} for model in (opening, iris)},
                  'matlab_runtime_equivalence_verified': False, 'sclera_ground_truth_available': False,
                  'professional_quality_evaluated': False, 'production_enabled': False}
        (args.output / 'report.json').write_text(json.dumps(report, indent=2, allow_nan=False), encoding='utf-8')
        (args.output / 'index.html').write_text('''<!doctype html><html lang="ru"><meta charset="utf-8">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src 'self'; style-src 'unsafe-inline'">
<title>Eyes · исследование сегментации</title><style>
body{background:#16191f;color:#eee;font:16px/1.5 system-ui;margin:30px}main{max-width:1400px;margin:auto}
figure{margin:20px 0}img{width:48%;height:auto;margin-right:1%}a{color:#8ed8eb}
</style><main><h1>Eyes · исследование сегментации</h1>
<p>Зелёный: область глаза; синий: возможная радужка; фиолетовый: кандидат области белка после исключений.
Это анализ масок. Сосуды не обнаруживаются и не удаляются, фотография не исправляется.
Разметки склеры для оценки здесь нет; пригодность для Beauty-ретуши не подтверждена.</p>'''
            + figures + '<p><a href="candidate-support.png">Кандидат маски</a> · '
            '<a href="protected.png">Исключения</a> · <a href="report.json">Отчёт</a></p></main>', encoding='utf-8')
        print(json.dumps({key: report[key] for key in ('detected_faces', 'candidate_pixels', 'source_unchanged', 'seconds_excluding_load_save')}))
    finally:
        faces.close()
        opening.close()
        iris.close()
        if semantic:
            semantic.close()


if __name__ == '__main__':
    main()
