"""Review native neural hair boundaries and optional experimental proposal reconstruction."""
import argparse
import html
import json
from pathlib import Path
from threading import Event
import time

import numpy as np
from PIL import Image

from beautystudio.imaging import as_rgb8, composite, load_rgb, save_rgb
from beautystudio.model_store import digest
from scripts.review_hair_analysis import native_map
from training.hair_analysis import HAIR_SHA256, MODNET_SHA256
from training.trimap_matting import (MODEL_SHA256, TrimapMatte, compositing_selection, make_trimap,
                                    peripheral_proposals, refine_native, validate_trimap)


def review(args):
    source_sha = digest(args.input)
    source, profile = load_rgb(args.input)
    parent = json.loads((args.analysis / 'report.json').read_text(encoding='utf-8'))
    if (parent.get('protocol') != 'hair-matting-review-v1' or parent['source_sha256'] != source_sha
            or parent['modnet_sha256'] != MODNET_SHA256 or parent['hair_sha256'] != HAIR_SHA256
            or parent['native_shape'] != list(source.shape) or not parent.get('detail')):
        raise ValueError('Need a matching full/detail hair-analysis report for this source.')
    bounds = parent['detail']['bounds']
    if (len(bounds) != 4 or any(type(v) is not int for v in bounds)
            or not 0 <= bounds[0] < bounds[2] <= source.shape[1]
            or not 0 <= bounds[1] < bounds[3] <= source.shape[0]):
        raise ValueError('Invalid native head coordinates.')
    x0, y0, x1, y1 = bounds
    crop = source[y0:y1, x0:x1]
    if crop.shape[0] * crop.shape[1] > 12_000_000:
        raise ValueError('Native detail region exceeds 12 MP.')
    probabilities = args.analysis / 'detail-probabilities.npz'
    with np.load(probabilities, allow_pickle=False) as data:
        alpha, hair = data['person_alpha'], data['hair_probability']
    for value in (alpha, hair):
        if value.ndim != 2 or not np.isfinite(value).all() or value.min() < 0 or value.max() > 1:
            raise ValueError('Invalid parent probabilities.')
    coarse, hair = native_map(alpha, crop.shape[:2]), native_map(hair, crop.shape[:2])
    if args.trimap:
        with Image.open(args.trimap) as image:
            if image.mode != 'L':
                raise ValueError('Reviewed trimap must be a grayscale PNG, not silently converted.')
            trimap = np.asarray(image).copy()
        validate_trimap(trimap, crop.shape[:2])
    else:
        trimap = make_trimap(coarse, args.radius)
    args.output.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    model = TrimapMatte(args.model_dir / 'model.onnx', args.device)
    try:
        refined, tiling = refine_native(model, crop, trimap, tile=args.tile, overlap=args.tile // 4)
        repair_mask, proposals = peripheral_proposals(refined, hair, trimap)
        mask = compositing_selection(refined, repair_mask)
        proposals['repair_pixels'] = proposals.pop('pixels')
        proposals['compositing_pixels'] = int(np.count_nonzero(mask))
        proposals['compositing_alpha_threshold'] = .02
        np.savez_compressed(args.output / 'native-probabilities.npz', alpha=refined, coarse=coarse)
        Image.fromarray(trimap).save(args.output / 'trimap.png')
        Image.fromarray(mask).save(args.output / 'proposal-mask.png')
        Image.fromarray(repair_mask).save(args.output / 'repair-mask.png')
        Image.fromarray(np.rint(refined * 65535).astype(np.uint16)).save(args.output / 'native-alpha16.png')
        panels = [('source', as_rgb8(crop)), ('coarse', np.rint(coarse * 255).astype(np.uint8)),
                  ('trimap-view', trimap), ('refined', np.rint(refined * 255).astype(np.uint8))]
        overlay = as_rgb8(crop).copy()
        overlay[mask > 0] = np.rint(.4 * overlay[mask > 0] + .6 * np.array([220, 70, 235])).astype(np.uint8)
        panels.append(('proposals', overlay))
        reconstruction = {'performed': False}
        if args.render_proposals:
            from beautystudio.engines import HealEngine
            if np.count_nonzero(repair_mask) > repair_mask.size * .05:
                raise ValueError('Experimental proposal area exceeds 5%; review the mask before reconstruction.')
            engine = HealEngine(device=args.device)
            try:
                prediction = engine.predict(crop, repair_mask, Event(), lambda *_: None)
                effect = composite(crop, prediction, mask, 1)
                if not np.array_equal(effect[mask == 0], crop[mask == 0]):
                    raise ValueError('Reconstruction changed pixels outside proposed regions.')
                save_rgb(args.output / 'experimental-effect.png', effect, profile)
                panels.append(('experimental-effect-view', as_rgb8(effect)))
                reconstruction = {'performed': True, 'model_executed': engine.runner is not None,
                                  'providers': engine.provider, 'fallback': engine.fallback,
                                  'changed_pixels': int(np.any(effect != crop, axis=2).sum()),
                                  'outside_mask_changed': 0, 'reviewed_mask': False,
                                  'professional_quality_verified': False}
            finally:
                engine.runner = None
        figures = []
        for name, pixels in panels:
            image = Image.fromarray(pixels)
            image.thumbnail((1280, 1280), Image.Resampling.BILINEAR)
            image.save(args.output / (name + '.png'))
            figures.append(f'<figure><figcaption>{html.escape(name)}</figcaption><img src="{name}.png" alt="{name}"></figure>')
        if digest(args.input) != source_sha:
            raise ValueError('Source file changed during analysis.')
        report = {'protocol': 'native-hair-matting-v2', 'source_sha256': source_sha, 'source_unchanged': True,
                  'parent_report_sha256': digest(args.analysis / 'report.json'), 'parent_probabilities_sha256': digest(probabilities),
                  'vitmatte_sha256': MODEL_SHA256, 'bounds': bounds, 'native_shape': list(crop.shape),
                  'native_dtype': str(crop.dtype), 'trimap_origin': 'external' if args.trimap else 'automatic-coarse-alpha',
                  'trimap_sha256': digest(args.output / 'trimap.png'), 'radius': None if args.trimap else args.radius,
                  'providers': model.session.get_providers(), 'fallback': model.fallback, 'tiling': tiling,
                  'proposals': proposals, 'reconstruction': reconstruction, 'seconds': time.perf_counter() - started,
                  'training_performed': False, 'production_enabled': False,
                  'hair_alpha_ground_truth_available': False, 'learned_stray_hair_classifier': False,
                  'source_hashes_at_run': {name: digest(Path(__file__).resolve().parents[1] / name) for name in
                                          ('training/trimap_matting.py', 'scripts/review_native_hair.py')}}
        (args.output / 'report.json').write_text(json.dumps(report, indent=2, allow_nan=False), encoding='utf-8')
        (args.output / 'index.html').write_text('''<!doctype html><html lang="ru"><meta charset="utf-8">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src 'self'; style-src 'unsafe-inline'">
<title>Волосы · анализ в исходном масштабе</title><style>body{background:#16191f;color:#eee;font:16px/1.5 system-ui;margin:28px}
main{display:grid;grid-template-columns:repeat(3,1fr);gap:18px}figure{margin:0}img{width:100%}a{color:#8ed8eb}</style>
<h1>Волосы · анализ в исходном масштабе</h1><p>ViTMatte уточняет alpha по RGB и trimap без уменьшения участков.
Чёрные/белые зоны trimap сохранены точно. Экранные превью уменьшены; исходные карты доступны ниже.</p>
<p>Фиолетовый цвет — геометрические предложения по нейросетевой маске, а не распознанные ненужные волосы.
Они могут включать намеренные локоны. LaMa получает расширенную маску восстановления; результат применяется только
внутри предложенных областей с alpha ≥0.02. Область применения и область восстановления сохраняются отдельно.
Результат не прошёл профессиональную проверку и не включён в Photoshop. Исходная фотография не изменена.</p><main>'''
            + ''.join(figures) + '</main><p><a href="report.json">Отчёт</a> · <a href="native-alpha16.png">Alpha16</a> · '
              '<a href="proposal-mask.png">Маска применения</a> · <a href="repair-mask.png">Маска восстановления</a> · '
              '<a href="trimap.png">Trimap</a></p>', encoding='utf-8')
        print(json.dumps({key: report[key] for key in ('native_shape', 'tiling', 'proposals', 'reconstruction', 'seconds')}))
        return report
    finally:
        model.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--analysis', type=Path, required=True)
    parser.add_argument('--model-dir', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--trimap', type=Path)
    parser.add_argument('--radius', type=int, default=32)
    parser.add_argument('--tile', type=int, choices=[256, 512, 768], default=768)
    parser.add_argument('--device', choices=['auto', 'cpu'], default='auto')
    parser.add_argument('--render-proposals', action='store_true')
    review(parser.parse_args())
