"""Recalculate native-context diagnostics and evaluate the contextual checkpoint on CPU."""
import hashlib
import json
import time

import numpy as np
from PIL import Image, ImageDraw
import torch

from beautystudio.model_store import ROOT, digest
from training.blemish_candidate import load_detector
from training.data import read_rgb
from training.partial_skin import load
from training.skin_context import VARIANTS, context_window, label_bands
from training.skin_transfer import DecoderTail
from training.skin_transfer import normalized
from training.train_partial_skin import metrics


def read(name):
    return json.loads((ROOT / name).read_text(encoding='utf-8'))


def overlay(rgb, selected, color):
    result = rgb.copy()
    result[selected] = np.rint(.55 * rgb[selected] + .45 * np.array(color)).astype(np.uint8)
    return result


def pool(records):
    return {'candidate_recall': sum(row['true_positive'] for row in records) / sum(row['candidate_pixels'] for row in records),
            'retained_false_positive_rate': sum(row['false_positive'] for row in records) / sum(row['retained_pixels'] for row in records)}


def main():
    inference_path = ROOT / 'runs/scin-native-context-v1/report.json'
    training_path = ROOT / 'runs/scin-context-training-v1/report.json'
    inference = json.loads(inference_path.read_text(encoding='utf-8'))
    training = json.loads(training_path.read_text(encoding='utf-8'))
    assert inference['completed'] and training['completed']
    assert digest(inference_path) == training['plan']['context_report_sha256']
    for path, body in ((inference_path, inference), (training_path, training)):
        for name, checksum in body['plan']['code_sha256'].items():
            assert digest(ROOT / name) == checksum
        for name, checksum in body['files_sha256'].items():
            assert digest(path.parent / name) == checksum
    assert training['backbone_before_sha256'] == training['backbone_after_sha256']
    old_training = ROOT / training['plan']['control_report']
    assert digest(old_training) == training['plan']['control_report_sha256']
    np.testing.assert_array_equal(np.load(training_path.parent / 'view-schedule.npy', allow_pickle=False),
                                  np.load(old_training.parent / 'view-schedule.npy', allow_pickle=False))
    _, samples = load(ROOT / training['plan']['manifest'], allow_drafts=True)
    output = ROOT / '.artifacts/scin-context-training-review-v1'
    output.mkdir(exist_ok=False)
    torch.set_num_threads(4)
    model = load_detector(ROOT / training['plan']['model_source']).eval()
    state = torch.load(training_path.parent / 'selected-tail.pt', map_location='cpu', weights_only=True)
    assert state['plan_sha256'] == training['plan_sha256']
    tail = DecoderTail(model)
    tail.load_state_dict(state['tail'], strict=True)
    tail.install(model)
    rows = []
    diagnostic_records = {split: {name: {band: [] for band in ('all', 'edge64', 'interior')}
                                  for name in VARIANTS} for split in ('train', 'validation')}
    with torch.inference_mode():
        for row, rgb, labels in samples:
            full = read_rgb(ROOT / row['source_image'])
            assert digest(ROOT / row['source_image']) == row['source_image_sha256']
            diagnostic = next(item for item in inference['rows'] if item['id'] == row['id'])
            for name, (mode, halo) in VARIANTS.items():
                pixels, metadata = context_window(full, row['origin_xy'], mode, halo)
                record = diagnostic['variants'][name]
                assert record['geometry'] == metadata
                assert hashlib.sha256(pixels.tobytes()).hexdigest() == record['input_pixels_sha256']
                scores = np.load(inference_path.parent / record['file'], allow_pickle=False)
                assert scores.shape == (384, 384) and scores.dtype == np.float32
                assert np.isfinite(scores).all() and scores.min() >= 0 and scores.max() <= 1
                for band, marks in label_bands(labels).items():
                    observed = metrics(scores, marks)
                    assert observed == record['metrics'][band]
                    diagnostic_records[row['split']][name][band].append(observed)
            trained = next(item for item in training['rows'] if item['id'] == row['id'])
            for name in ('baseline', 'selected'):
                scores = np.load(training_path.parent / (row['id'] + '-' + name + '.npy'), allow_pickle=False)
                assert scores.shape == (384, 384) and np.isfinite(scores).all()
                assert metrics(scores, labels) == trained[name]
            if row['split'] != 'validation':
                continue
            pixels, _ = context_window(full, row['origin_xy'], 'source', 192)
            begin = time.monotonic()
            cpu = model(normalized(pixels, 'cpu')).sigmoid()[..., 192:576, 192:576].squeeze().numpy()
            seconds = time.monotonic() - begin
            old_crop = np.load(inference_path.parent / (row['id'] + '-crop.npy'), allow_pickle=False)
            control = np.load(inference_path.parent / (row['id'] + '-source192.npy'), allow_pickle=False)
            selected = np.load(training_path.parent / (row['id'] + '-selected.npy'), allow_pickle=False)
            cpu_path = output / (row['id'] + '-cpu.npy')
            np.save(cpu_path, cpu, allow_pickle=False)
            draft = overlay(overlay(rgb, labels == 0, [0, 240, 220]), labels == 1, [255, 65, 75])
            panels = [('Original', rgb), ('Draft: candidate / retain', draft),
                      ('Old training; crop', overlay(rgb, old_crop >= .5, [255, 65, 75])),
                      ('Old training; real halo192', overlay(rgb, control >= .5, [255, 65, 75])),
                      ('Context training; halo192', overlay(rgb, selected >= .5, [255, 65, 75]))]
            canvas = Image.new('RGB', (384 * len(panels), 420), '#20252b')
            draw = ImageDraw.Draw(canvas)
            for index, (title, values) in enumerate(panels):
                draw.text((384 * index + 10, 10), title, fill='white')
                canvas.paste(Image.fromarray(values), (384 * index, 36))
            comparison = output / (row['id'] + '-comparison.png')
            canvas.save(comparison)
            rows.append({'id': row['id'], 'cpu_seconds': seconds, 'cpu_file': cpu_path.name,
                         'cpu_file_sha256': digest(cpu_path), 'cpu_max_probability_difference': float(np.abs(cpu - selected).max()),
                         'cpu_threshold_disagreements': int(np.sum((cpu >= .5) != (selected >= .5))),
                         'cpu_metrics': metrics(cpu, labels), 'selected_metrics': metrics(selected, labels),
                         'context_control_metrics': metrics(control, labels), 'old_crop_metrics': metrics(old_crop, labels),
                         'comparison': comparison.name, 'comparison_sha256': digest(comparison)})
    for split, variants in diagnostic_records.items():
        for name, bands in variants.items():
            for band, records in bands.items():
                aggregate = inference['aggregates'][split][name][band]
                for key in ('candidate_pixels', 'retained_pixels', 'unknown_pixels', 'true_positive', 'false_positive'):
                    assert sum(row[key] for row in records) == aggregate[key]
    assert pool([row['selected_metrics'] for row in rows]) == training['actual_validation']
    result = {'completed': True, 'inference_report_sha256': digest(inference_path),
              'training_report_sha256': digest(training_path), 'code_sha256': digest(ROOT / 'scripts/review_skin_context.py'),
              'diagnostic': inference['aggregates'], 'diagnostic_pilot_gates': inference['pilot_gates'],
              'training': {'selected_step': training['selected_step'], 'actual_validation': training['actual_validation'],
                           'gates': training['pilot_gates'], 'seconds': training['seconds'],
                           'initial_cached_full_max_logit_difference': training['initial_cached_full_max_logit_difference'],
                           'selected_cached_full_max_probability_difference': training['selected_cached_full_max_probability_difference'],
                           'control_reproduction_max_probability_difference': training['control_baseline_max_probability_difference']},
              'rows': rows, 'diagnostic_predictions_recomputed': 100, 'trained_predictions_recomputed': 40,
              'same_training_view_schedule': True, 'cpu_executed_validation_crops': 3,
              'expert_verified': False, 'independent_test': False, 'production_enabled': False,
              'photos_retouched': False, 'cpu_cuda_equivalence_tolerance_predeclared': False}
    target = ROOT / 'docs/results/scin-native-context-v1.json'
    with target.open('x', encoding='utf-8') as stream:
        json.dump(result, stream, indent=2)
    print(json.dumps({'completed': True, 'validation': result['training'], 'cpu_crops': len(rows)}))


if __name__ == '__main__':
    main()
