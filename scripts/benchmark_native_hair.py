"""Controlled strand reconstruction with known synthetic alpha/targets, never Beauty ground truth."""
import argparse
import json
from pathlib import Path
from threading import Event
import time

import numpy as np
from PIL import Image, ImageDraw

from beautystudio.engines import HealEngine
from beautystudio.imaging import as_rgb8, composite, load_rgb
from beautystudio.model_store import digest
from training.trimap_matting import MODEL_SHA256, TrimapMatte, compositing_selection, make_trimap, peripheral_proposals, refine_native


CASES = [('dark-fine', (35, 22, 18), 1, 0), ('blond-fine', (190, 160, 105), 1, 1),
         ('brown-medium', (65, 36, 20), 2, 0), ('dark-thick', (25, 20, 15), 4, 1),
         ('blue-low-contrast', (49, 63, 107), 1, 0), ('no-strands', (65, 36, 20), 0, 1)]


def fixture(background, color, width):
    # Analytic silhouettes, not generated portraits or manually retouched targets.
    scale, size = 4, 512
    core = Image.new('L', (size * scale, size * scale))
    ImageDraw.Draw(core).ellipse(tuple(v * scale for v in (146, 170, 366, 390)), fill=255)
    hair = Image.new('L', core.size)
    if width:
        draw = ImageDraw.Draw(hair)
        for angle in np.linspace(-np.pi, 0, 9):
            radial = np.array([np.cos(angle), np.sin(angle)])
            tangent = np.array([-radial[1], radial[0]])
            start = np.array([256, 280]) + radial * 95
            points = [tuple((start + radial * (145 * t) + tangent * (32 * np.sin(np.pi * t))) * scale)
                      for t in np.linspace(0, 1, 180)]
            draw.line(points, fill=255, width=width * scale)
    core_alpha = np.array(core.resize((size, size), Image.Resampling.BOX), dtype=np.float32) / 255
    hair_alpha = np.array(hair.resize((size, size), Image.Resampling.BOX), dtype=np.float32) / 255
    alpha = 1 - (1 - core_alpha) * (1 - hair_alpha)
    foreground = np.array(color, np.float32)
    def compose(a):
        return np.rint(background * (1 - a[..., None]) + foreground * a[..., None]).clip(0, 255).astype(np.uint8)
    return compose(alpha), compose(core_alpha), alpha, core_alpha


def benchmark(args):
    source_sha = digest(args.input)
    source = as_rgb8(load_rgb(args.input)[0])
    if source.shape[0] < 1024 or source.shape[1] < 1536:
        raise ValueError('Need a larger technical source for two fixed native background patches.')
    backgrounds = [source[256:768, :512], source[256:768, -512:]]
    args.output.mkdir(parents=True, exist_ok=False)
    plan = {'protocol': 'synthetic-strand-component-v2', 'cases': CASES, 'source_sha256': source_sha,
            'compositing': 'Dilated repair context remains unchanged where refined alpha < 0.02.',
            'background_bounds': [[0, 256, 512, 768], [source.shape[1]-512, 256, source.shape[1], 768]],
            'fixture': '512px analytic opaque core plus supersampled curved strands; known alpha and clean target.',
            'hair_gate': 'Oracle all-ones support; not an evaluation of HairSegmenter or removable-strand semantics.',
            'coarse_alpha': 'Ground truth downsampled to 64 and bilinearly enlarged; no MODNet evaluation.',
            'trimap_radius': 8, 'real_portrait_quality': False,
            'model_sha256': MODEL_SHA256,
            'source_hashes': {p: digest(Path(__file__).resolve().parents[1] / p) for p in
                              ('training/trimap_matting.py', 'scripts/benchmark_native_hair.py')}}
    (args.output / 'plan.json').write_text(json.dumps(plan, indent=2), encoding='utf-8')
    matte, heal = TrimapMatte(args.model_dir / 'model.onnx', args.device), HealEngine(device=args.device)
    rows, figures = [], []
    started = time.perf_counter()
    try:
        for name, color, width, background in CASES:
            image, target, alpha, core = fixture(backgrounds[background], color, width)
            coarse = np.asarray(Image.fromarray(alpha).resize((64, 64), Image.Resampling.BOX)
                                .resize((512, 512), Image.Resampling.BILINEAR))
            trimap = make_trimap(coarse, radius=8)
            refined, _ = refine_native(matte, image, trimap, tile=512, overlap=128)
            repair_mask, proposal_report = peripheral_proposals(refined, np.ones_like(refined), trimap)
            mask = compositing_selection(refined, repair_mask)
            result = composite(image, heal.predict(image, repair_mask, Event(), lambda *_: None), mask, 1)
            changed = np.any(image != target, axis=2)
            unknown = trimap == 128
            selected = mask > 0
            if not np.array_equal(result[~selected], image[~selected]):
                raise ValueError('Reconstruction changed an unselected pixel.')
            difference_before = np.abs(image.astype(np.float32) - target)
            difference_after = np.abs(result.astype(np.float32) - target)
            row = {'name': name, 'strand_width': width, 'true_changed_pixels': int(changed.sum()),
                   'selected_pixels': int(selected.sum()), 'repair_pixels': int(np.count_nonzero(repair_mask)),
                   'true_selected': int((selected & changed).sum()),
                   'other_selected': int((selected & ~changed).sum()),
                   'missed_changed': int((~selected & changed).sum()),
                   'selected_opaque_core': int((selected & (core == 1)).sum()),
                   'coarse_unknown_alpha_mae': float(np.abs(coarse - alpha)[unknown].mean()),
                   'refined_unknown_alpha_mae': float(np.abs(refined - alpha)[unknown].mean()),
                   'input_mae_all': float(difference_before.mean()), 'result_mae_all': float(difference_after.mean()),
                   'input_mae_strands': float(difference_before[changed].mean()) if changed.any() else 0,
                   'result_mae_strands': float(difference_after[changed].mean()) if changed.any() else 0,
                   'outside_mask_changed': 0, 'proposals': proposal_report}
            rows.append(row)
            cards = []
            for label, pixels in [('source', image), ('target', target), ('result', result),
                                  ('true-alpha', np.rint(alpha*255).astype(np.uint8)),
                                  ('refined-alpha', np.rint(refined*255).astype(np.uint8)), ('mask', mask)]:
                filename = name + '-' + label + '.png'
                Image.fromarray(pixels).save(args.output / filename)
                cards.append(f'<figure><figcaption>{label}</figcaption><img src="{filename}" alt="{label}"></figure>')
            figures.append('<h2>' + name + '</h2><section>' + ''.join(cards) + '</section>')
        if digest(args.input) != source_sha:
            raise ValueError('Source file changed.')
        report = {'protocol': plan['protocol'], 'plan_sha256': digest(args.output / 'plan.json'), 'cases': rows,
                  'seconds': time.perf_counter()-started, 'matting_providers': matte.session.get_providers(),
                  'inpainting_providers': heal.provider, 'source_unchanged': True,
                  'training_performed': False, 'professional_quality_verified': False, 'production_enabled': False}
        (args.output / 'report.json').write_text(json.dumps(report, indent=2, allow_nan=False), encoding='utf-8')
        (args.output / 'index.html').write_text('''<!doctype html><html lang="ru"><meta charset="utf-8">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src 'self'; style-src 'unsafe-inline'">
<title>Контролируемые пряди · компонентная проверка</title><style>body{background:#16191f;color:#eee;font:16px/1.5 system-ui;margin:28px}
section{display:grid;grid-template-columns:repeat(3,1fr);gap:12px}figure{margin:0}img{width:100%}a{color:#8ed8eb}</style>
<h1>Контролируемые пряди</h1><p>Аналитические фигуры с добавленными линиями и известным эталоном.
Проверяются alpha и восстановление внутри маски. Trimap создан из известной alpha;
область волос считается известной. Это не оценка распознавания причёски или качества Beauty-ретуши.</p>'''
            + ''.join(figures) + '<p><a href="report.json">Результаты</a> · <a href="plan.json">Протокол</a></p>', encoding='utf-8')
        print(json.dumps({'cases': len(rows), 'seconds': report['seconds'], 'rows': rows}))
    finally:
        matte.close()
        heal.runner = None


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--model-dir', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', choices=['auto', 'cpu'], default='auto')
    benchmark(parser.parse_args())
