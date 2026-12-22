"""Render sparse vessel supervision locally, with source attribution and unknown pixels."""
import argparse
import html
import json
from pathlib import Path

import numpy as np
from PIL import Image

from beautystudio.model_store import digest
from training.vessel_annotations import load_patches


def review(manifest, annotations, output):
    patches = load_patches(manifest, annotations)
    output.mkdir(parents=True, exist_ok=False)
    rows, figures = [], []
    for index, patch in enumerate(patches):
        overlay = patch.rgb.copy()
        for label, color in [(0, [40, 135, 250]), (1, [50, 240, 100])]:
            selected = patch.labels == label
            overlay[selected] = np.rint(.3 * overlay[selected] + .7 * np.array(color)).astype(np.uint8)
        Image.fromarray(patch.rgb).save(output / f'patch-{index:02d}-source.png')
        Image.fromarray(overlay).save(output / f'patch-{index:02d}-labels.png')
        Image.fromarray(patch.labels).save(output / f'patch-{index:02d}-partial-mask.png')
        row = {'id': patch.identifier, 'source_id': patch.source_id, 'split': patch.split,
               'vessel_pixels': int((patch.labels == 1).sum()), 'retained_pixels': int((patch.labels == 0).sum()),
               'unknown_pixels': int((patch.labels == 255).sum()), 'total_pixels': int(patch.labels.size)}
        rows.append(row)
        credit = html.escape(patch.metadata['author'] + ' / ' + patch.metadata['license'])
        source_link = html.escape(patch.metadata['source_page'], quote=True)
        license_link = html.escape(patch.metadata['license_url'], quote=True)
        figures.append(f'<figure><figcaption>{html.escape(patch.identifier)} · {html.escape(patch.split)} · '
                       f'<a href="{source_link}">{credit}</a> · <a href="{license_link}">Условия</a></figcaption>'
                       f'<img src="patch-{index:02d}-source.png" alt="Исходник">'
                       f'<img src="patch-{index:02d}-labels.png" alt="Частичная разметка"></figure>')
    report = {'protocol': 'partial-vessel-annotation-review-v1', 'manifest_sha256': digest(manifest),
              'annotation_sha256': digest(annotations), 'patches': rows,
              'training_sources': len({p.source_id for p in patches if p.split == 'train'}),
              'validation_sources': len({p.source_id for p in patches if p.split == 'val'}),
              'expert_verified': False, 'subject_disjointness_verified': False,
              'reserved_source_loaded': False, 'production_enabled': False}
    (output / 'report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    (output / 'index.html').write_text('''<!doctype html><html lang="ru"><meta charset="utf-8">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src 'self'; style-src 'unsafe-inline'">
<title>Eyes · частичная разметка сосудов</title><style>body{background:#16191f;color:#eee;font:16px/1.5 system-ui;margin:30px}
figure{margin:28px 0}img{width:45%;max-width:512px;margin-right:2%;image-rendering:pixelated}a{color:#8ed8eb}</style>
<h1>Eyes · частичная разметка сосудов</h1><p>Зелёный: отмеченные сосудистые линии; синий: явно сохраняемые участки.
Остальные пиксели не размечены и исключаются из функции потерь. Разметка сделана ассистентом, без экспертной проверки.
Это исследовательские метки, не медицинская оценка и не эталон профессиональной ретуши.</p>'''
        + ''.join(figures) + '<p><a href="report.json">Численный отчёт</a></p>', encoding='utf-8')
    print(json.dumps({'patches': len(rows), 'vessel_pixels': sum(r['vessel_pixels'] for r in rows),
                      'retained_pixels': sum(r['retained_pixels'] for r in rows),
                      'unknown_pixels': sum(r['unknown_pixels'] for r in rows), 'expert_verified': False}))
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--annotations', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    review(args.manifest, args.annotations, args.output)
