"""Inspect native vessel predictions, sparse labels, and actual CPU/GPU equivalence."""
import argparse
import html
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from beautystudio.model_store import digest
from training.train_vessels import counts, metrics
from training.vessel_annotations import load_patches
from training.vessel_candidate import VesselCandidate
from training.vessel_export import load_network
from training.vessel_network import padded_tensor


def review(manifest, annotations, checkpoint, model_dir, output):
    torch.set_num_threads(4)
    patches = load_patches(manifest, annotations)
    network, state = load_network(checkpoint)
    config = state['configuration']
    if digest(manifest) != config['manifest_sha256'] or digest(annotations) != config['annotation_sha256']:
        raise ValueError('Review sources must match the frozen training protocol.')
    training_report = json.loads((checkpoint.parent / 'report.json').read_text(encoding='utf-8'))
    if training_report['manifest_sha256'] != config['manifest_sha256'] or training_report['annotation_sha256'] != config['annotation_sha256']:
        raise ValueError('Training report provenance mismatch.')
    cpu, automatic = VesselCandidate(model_dir, 'cpu'), VesselCandidate(model_dir, 'auto')
    if cpu.card['source_checkpoint_sha256'] != digest(checkpoint):
        raise ValueError('ONNX/checkpoint provenance mismatch.')
    original_hashes = {p.source_id: p.metadata['source_image_sha256'] for p in patches}
    output.mkdir(parents=True, exist_ok=False)
    rows, figures = [], []
    for index, patch in enumerate(patches):
        height, width = patch.labels.shape
        image = padded_tensor(patch.rgb)
        with torch.inference_mode():
            expected = network(torch.from_numpy(image)).sigmoid().numpy()[0, 0, :height, :width]
        probability = cpu.predict_tensor(image)[0, 0, :height, :width]
        gpu_probability = automatic.predict_tensor(image)[0, 0, :height, :width]
        parity = {'torch_onnx_max_absolute_error': float(np.abs(expected - probability).max()),
                  'cpu_auto_max_absolute_error': float(np.abs(probability - gpu_probability).max()),
                  'cpu_auto_threshold_differing_pixels': {str(t): int(((probability >= t) != (gpu_probability >= t)).sum())
                                                          for t in (.5, .9, .95)},
                  'torch_onnx_threshold_differing_pixels': {str(t): int(((probability >= t) != (expected >= t)).sum())
                                                           for t in (.5, .9, .95)}}
        if max(parity['torch_onnx_max_absolute_error'], parity['cpu_auto_max_absolute_error']) > 1e-4:
            raise ValueError('Real-crop runtime equivalence failed.')
        overlay = patch.rgb.copy()
        selected = probability >= .5
        for label, color in [(255, [250, 190, 30]), (0, [250, 50, 180]), (1, [50, 240, 100])]:
            mask = selected & (patch.labels == label)
            overlay[mask] = np.rint(.3 * overlay[mask] + .7 * np.array(color)).astype(np.uint8)
        Image.fromarray(patch.rgb).save(output / f'patch-{index:02d}-source.png')
        Image.fromarray(overlay).save(output / f'patch-{index:02d}-predicted.png')
        Image.fromarray(np.rint(probability * 255).astype(np.uint8)).save(output / f'patch-{index:02d}-probability.png')
        np.savez_compressed(output / f'patch-{index:02d}-raw.npz', probability=probability, labels=patch.labels)
        row = {'id': patch.identifier, 'source_id': patch.source_id, 'split': patch.split, **parity,
               'thresholds': {str(t): counts(probability, patch.labels, t) for t in (.5, .9, .95)}}
        rows.append(row)
        credit = html.escape(patch.metadata['author'] + ' / ' + patch.metadata['license'])
        source_link = html.escape(patch.metadata['source_page'], quote=True)
        license_link = html.escape(patch.metadata['license_url'], quote=True)
        figures.append(f'<figure><figcaption>{html.escape(patch.identifier)} · {html.escape(patch.split)} · '
                       f'<a href="{source_link}">{credit}</a> · <a href="{license_link}">Условия</a></figcaption>'
                       f'<img src="patch-{index:02d}-source.png" alt="Исходный участок">'
                       f'<img src="patch-{index:02d}-predicted.png" alt="Предсказание при пороге 0,5">'
                       f'<img src="patch-{index:02d}-probability.png" alt="Вероятность сосуда"></figure>')
    # Verify only referenced train/validation files; reserved source is not opened.
    source_rows = json.loads(manifest.read_text(encoding='utf-8'))['samples']
    for row in source_rows:
        if row['id'] in original_hashes and digest(manifest.parent / row['image']) != original_hashes[row['id']]:
            raise ValueError('Source photograph changed during review.')
    report = {'protocol': 'partial-vessel-review-v1', 'checkpoint_step': state['step'],
              'checkpoint_sha256': digest(checkpoint), 'model_sha256': cpu.card['sha256'],
              'manifest_sha256': digest(manifest), 'annotation_sha256': digest(annotations),
              'checkpoint_selection': f'Explicit {checkpoint.name} at step {state["step"]}; no production promotion.',
              'lowest_validation_loss_step': training_report['best_step'],
              'auto_session_providers': automatic.session.get_providers(), 'fallback': automatic.fallback,
              'patches': rows, 'aggregates': {split: {str(t): metrics([r['thresholds'][str(t)] for r in rows if r['split'] == split])
                                                    for t in (.5, .9, .95)} for split in ('train', 'val')},
              'source_files_unchanged': True, 'rgb_processing_performed': False, 'reserved_source_loaded': False,
              'independent_test_performed': False, 'expert_verified': False, 'production_enabled': False,
              'limitations': 'Sparse non-expert labels, three training sources and one validation source. '
              'Unknown pixels are not negatives; selected unknown pixels cannot be scored for correctness. '
              'Source groups are separate; subject disjointness is unverified. No full-image precision or retouch-quality claim.'}
    (output / 'report.json').write_text(json.dumps(report, indent=2, allow_nan=False), encoding='utf-8')
    (output / 'index.html').write_text('''<!doctype html><html lang="ru"><meta charset="utf-8">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src 'self'; style-src 'unsafe-inline'">
<title>Eyes · первый опыт обучения сосудов</title><style>body{background:#16191f;color:#eee;font:16px/1.5 system-ui;margin:30px}
figure{margin:28px 0}img{width:30%;max-width:512px;margin-right:2%;image-rendering:pixelated}a{color:#8ed8eb}</style>
<h1>Eyes · первый опыт обучения сосудов</h1><p>Показан явно указанный обученный checkpoint для исследования ошибок.
Автоматическая ретушь отключена.</p>
<p>Слева исходник, в центре предсказание при пороге 0,5, справа вероятность. Зелёный: найденная положительная метка;
розовый: ошибочно выделенный сохраняемый участок; жёлтый: выделенный пиксель без метки, правильность неизвестна.
Разметка частичная, выполнена ассистентом без экспертной проверки. RGB исходных фотографий не изменён.</p>'''
        + f'<p>Шаг checkpoint: {state["step"]}. Минимум validation loss: шаг {training_report["best_step"]}; '
          'шаг 0 обозначает начальную необученную сеть.</p>'
        + ''.join(figures) + '<p><a href="report.json">Численный отчёт</a></p>', encoding='utf-8')
    cpu.close()
    automatic.close()
    print(json.dumps({'patches': len(rows), 'validation': report['aggregates']['val'],
                      'max_torch_onnx_error': max(r['torch_onnx_max_absolute_error'] for r in rows),
                      'max_cpu_auto_error': max(r['cpu_auto_max_absolute_error'] for r in rows),
                      'production_enabled': False}))
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--annotations', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--model-dir', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    review(args.manifest, args.annotations, args.checkpoint, args.model_dir, args.output)
