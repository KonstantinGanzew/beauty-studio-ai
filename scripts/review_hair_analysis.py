"""Local portrait alpha/hair analysis with an optional higher-detail head crop."""
import argparse
import html
import json
from pathlib import Path
import time

import cv2
import numpy as np
from PIL import Image

from beautystudio.imaging import as_rgb8, load_rgb
from beautystudio.model_store import digest
from training.hair_analysis import HAIR_SHA256, MODNET_SHA256, HairProbability, PortraitMatte, prepare_matte_tensor


def native_map(probability, shape):
    return np.asarray(Image.fromarray(probability).resize(shape[::-1], Image.Resampling.BILINEAR))


def hair_bounds(probability, source_shape, person_alpha=None):
    seed = probability >= .5
    if person_alpha is not None:
        if (person_alpha.ndim != 2 or not np.isfinite(person_alpha).all()
                or person_alpha.min() < 0 or person_alpha.max() > 1):
            raise ValueError('Invalid portrait alpha for selecting a detail region.')
        seed &= native_map(person_alpha, probability.shape) >= .95
    components, labels, stats, _ = cv2.connectedComponentsWithStats(seed.astype(np.uint8), connectivity=8)
    if components < 2:
        return None
    component = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    ys, xs = np.nonzero(labels == component)
    if len(xs) < 32:
        return None
    height, width = probability.shape
    x0, x1, y0, y1 = int(xs.min()), int(xs.max()) + 1, int(ys.min()), int(ys.max()) + 1
    margin = max(16, int(max(x1 - x0, y1 - y0) * .3))
    native_h, native_w = source_shape
    bounds = [max(0, int((x0 - margin) * native_w / width)), max(0, int((y0 - margin) * native_h / height)),
              min(native_w, int(np.ceil((x1 + margin) * native_w / width))),
              min(native_h, int(np.ceil((y1 + margin) * native_h / height)))]
    if min(bounds[2] - bounds[0], bounds[3] - bounds[1]) < 32:
        return None
    return bounds


def write_view(source, matte, hair, output, prefix):
    image = Image.fromarray(as_rgb8(source))
    image.thumbnail((1280, 1280), Image.Resampling.BILINEAR)
    image.save(output / f'{prefix}-source.png')
    for name, probability in [('alpha', matte), ('hair', hair)]:
        preview = Image.fromarray(np.rint(probability * 255).astype(np.uint8)).resize(image.size, Image.Resampling.BILINEAR)
        preview.save(output / f'{prefix}-{name}.png')
    np.savez_compressed(output / f'{prefix}-probabilities.npz', person_alpha=matte, hair_probability=hair)
    return (f'<figure><figcaption>{html.escape(prefix)}: исходник / прозрачность человека / вероятность волос</figcaption>'
            f'<img src="{prefix}-source.png" alt="Исходник для просмотра">'
            f'<img src="{prefix}-alpha.png" alt="Оценка прозрачности человека">'
            f'<img src="{prefix}-hair.png" alt="Вероятность волос"></figure>')


def review(args):
    checksum = digest(args.input)
    source, _ = load_rgb(args.input)
    if args.output.exists():
        raise ValueError('Use a new hair review directory.')
    matte_model = PortraitMatte(args.model_dir / 'model.onnx', args.device)
    hair_model = HairProbability(args.model_dir / 'hair_segmenter.tflite')
    started = time.perf_counter()
    try:
        tensor = prepare_matte_tensor(source)
        matte = matte_model.predict_tensor(tensor)[0, 0]
        hair = hair_model.predict(source)
        args.output.mkdir(parents=True)
        figures = write_view(source, matte, hair, args.output, 'full')
        region = hair_bounds(hair, source.shape[:2], matte) if args.hair_region else None
        detail = None
        if region:
            x0, y0, x1, y1 = region
            crop = source[y0:y1, x0:x1]
            crop_tensor = prepare_matte_tensor(crop)
            crop_matte = matte_model.predict_tensor(crop_tensor)[0, 0]
            crop_hair = hair_model.predict(crop)
            figures += write_view(crop, crop_matte, crop_hair, args.output, 'detail')
            detail = {'bounds': region, 'native_shape': list(crop.shape), 'matte_analysis_shape': list(crop_tensor.shape),
                      'hair_analysis_shape': list(crop_hair.shape),
                      'selection': 'Largest connected hair >=0.5 / person alpha >=0.95 intersection plus context. '
                      'One detail region only; not a stray-hair mask.'}
        # Full-resolution exports are interpolated probability maps, not new detail.
        for name, probability in [('person-alpha', matte), ('hair-probability', hair)]:
            native = native_map(probability, source.shape[:2])
            Image.fromarray(np.rint(native * 255).astype(np.uint8)).save(args.output / (name + '.png'))
        if digest(args.input) != checksum:
            raise ValueError('Source file changed during analysis.')
        report = {'protocol': 'hair-matting-review-v1', 'source_sha256': checksum,
                  'native_shape': list(source.shape), 'native_dtype': str(source.dtype),
                  'modnet_sha256': MODNET_SHA256, 'hair_sha256': HAIR_SHA256,
                  'matte_analysis_shape': list(tensor.shape), 'hair_analysis_shape': list(hair.shape),
                  'matte_providers': matte_model.session.get_providers(), 'matte_fallback': matte_model.fallback,
                  'hair_provider': 'MediaPipe CPU/XNNPACK', 'seconds': time.perf_counter() - started,
                  'detail': detail, 'source_file_unchanged': True, 'rgb_processing_performed': False,
                  'training_performed': False, 'stray_hair_detection': False, 'hair_removal': False,
                  'professional_quality_evaluated': False, 'production_enabled': False,
                  'limitations': 'Hair probability is not a flyaway classifier; person alpha is not a hair-only mask. '
                  'Full-size mask exports interpolate lower-resolution analysis and cannot create unseen strand detail. '
                  'Detail-crop predictions are shown separately, not silently merged into a retouched photograph.'}
        (args.output / 'report.json').write_text(json.dumps(report, indent=2, allow_nan=False), encoding='utf-8')
        (args.output / 'index.html').write_text('''<!doctype html><html lang="ru"><meta charset="utf-8">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src 'self'; style-src 'unsafe-inline'">
<title>Stray Hairs · исследование границ волос</title><style>body{background:#16191f;color:#eee;font:16px/1.5 system-ui;margin:28px}
img{width:32%;margin-right:1%;vertical-align:top}figure{margin:28px 0}a{color:#8ed8eb}</style>
<h1>Stray Hairs · исследование границ волос</h1><p>MODNet оценивает прозрачность человека, HairSegmenter — вероятность волос.
Это разные карты: ни одна не определяет автоматически, какие волосы следует удалить. Исходный RGB не изменён.</p>
<p>Полноразмерные маски получены интерполяцией анализа. Дополнительный кроп головы, если он найден, показан отдельно:
так можно увидеть влияние масштаба и контекста. Детектор выбившихся волос и восстановление фона ещё не реализованы.</p>'''
            + figures + '<p><a href="report.json">Численный отчёт</a> · <a href="person-alpha.png">Маска прозрачности</a> · '
              '<a href="hair-probability.png">Вероятность волос</a></p>', encoding='utf-8')
        print(json.dumps({key: report[key] for key in ('native_shape', 'native_dtype', 'matte_analysis_shape', 'seconds', 'source_file_unchanged')}))
        return report
    finally:
        matte_model.close()
        hair_model.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--model-dir', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', choices=['auto', 'cpu'], default='auto')
    parser.add_argument('--hair-region', action='store_true')
    args = parser.parse_args()
    review(args)
