"""Local neural decomposition review with exact integer reconstruction and optional skin support."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
from PIL import Image

from beautystudio.frequency import FrequencyModel, reconstruct, split_residual, structure_base
from beautystudio.imaging import as_rgb8, load_rgb, save_rgb
from beautystudio.model_store import digest


def review(args):
    source_sha = digest(args.input)
    source, profile = load_rgb(args.input)
    args.output.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    protected = np.zeros(source.shape[:2], np.uint8)
    if args.scope == 'skin':
        from beautystudio.engines import SkinEngine
        from beautystudio.faces import FaceEngine
        skin, faces = SkinEngine(), FaceEngine()
        try:
            mask = (skin.predict(source, 'both') >= .6).astype(np.uint8) * 255
            protection = faces.protect(source)
            protected = protection.mask
            mask[protected > 0] = 0
            face_report = {'detected': protection.detected, 'accepted': protection.accepted,
                           'search_limited': protection.search_limited, 'at_capacity': protection.at_capacity}
        finally:
            skin.close()
            faces.close()
    else:
        mask = np.full(source.shape[:2], 255, np.uint8)
        face_report = {'enabled': False}
    model = FrequencyModel(args.model_dir, args.device)
    try:
        base, inference = structure_base(model, source, mask, args.level)
        positive, negative = split_residual(source, base)
        result = reconstruct(base, positive, negative)
        if not np.array_equal(result, source) or not np.array_equal(base[mask == 0], source[mask == 0]):
            raise ValueError('Frequency reconstruction or support invariant failed.')
        for name, pixels in [('base', base), ('positive', positive), ('negative', negative)]:
            save_rgb(args.output / (name+'.png'), pixels, profile)
        Image.fromarray(mask).save(args.output / 'mask.png')
        Image.fromarray(protected).save(args.output / 'protected.png')
        figures = []
        display_source, display_base = as_rgb8(source), as_rgb8(base)
        detail = np.clip(128 + (display_source.astype(np.int16)-display_base.astype(np.int16))*4, 0, 255).astype(np.uint8)
        for name, pixels in [('source-view', display_source), ('base-view', display_base), ('detail-x4-view', detail)]:
            image = Image.fromarray(pixels)
            image.thumbnail((1280, 1280), Image.Resampling.BILINEAR)
            image.save(args.output / (name+'.png'))
            figures.append(f'<figure><figcaption>{name}</figcaption><img src="{name}.png" alt="{name}"></figure>')
        if digest(args.input) != source_sha:
            raise ValueError('Source file changed.')
        report = {'protocol': 'neural-frequency-review-v1', 'source_sha256': source_sha, 'source_unchanged': True,
                  'shape': list(source.shape), 'dtype': str(source.dtype), 'scope': args.scope,
                  'support_pixels': int(np.count_nonzero(mask)), 'face_protection': face_report,
                  'inference': inference, 'reconstruction_max_error': 0, 'outside_support_error': 0,
                  'files_sha256': {name: digest(args.output/name) for name in ('base.png', 'positive.png', 'negative.png', 'mask.png')},
                  'seconds': time.perf_counter()-started, 'professional_quality_verified': False,
                  'training_performed': False, 'production_enabled': False,
                  'limitations': 'Generic learned smoothing; exact reconstruction proves conservation, not correct separation of pores and color.',
                  'source_hashes': {name: digest(Path(__file__).resolve().parents[1]/name) for name in
                                    ('beautystudio/frequency.py', 'scripts/review_frequency.py')}}
        (args.output/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8')
        (args.output/'index.html').write_text('''<!doctype html><html lang="ru"><meta charset="utf-8">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src 'self'; style-src 'unsafe-inline'">
<title>Нейросетевое разложение · структура и текстура</title><style>body{background:#16191f;color:#eee;font:16px/1.5 system-ui;margin:28px}
main{display:grid;grid-template-columns:repeat(3,1fr);gap:16px}figure{margin:0}img{width:100%}a{color:#8ed8eb}</style>
<h1>Структура и текстура</h1><p>DeepFSPIS формирует основу, знаковый остаток хранится в двух отдельных слоях.
Сумма «основа + положительный − отрицательный» точно восстанавливает исходный RGB8/16 в Python.
Средняя картинка — отдельная основа, а не итоговая ретушь. Текстура показана с усилением ×4.</p>
<p>Модель обучена для общего сглаживания структуры, не на эталонах Beauty.
Точная реконструкция не доказывает правильное отделение пор и цвета.</p><main>'''+''.join(figures)+
            '</main><p><a href="report.json">Отчёт</a> · <a href="base.png">Основа</a> · <a href="positive.png">Положительный остаток</a> · '
            '<a href="negative.png">Отрицательный остаток</a> · <a href="mask.png">Область</a></p>',encoding='utf-8')
        print(json.dumps({key:report[key] for key in ('shape','dtype','support_pixels','inference','reconstruction_max_error','seconds')}))
    finally:
        model.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',type=Path,required=True)
    parser.add_argument('--model-dir',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--scope',choices=['skin','all'],default='skin')
    parser.add_argument('--level',type=float,default=.2)
    parser.add_argument('--device',choices=['auto','cpu'],default='auto')
    review(parser.parse_args())
