"""Audit all five case-held-out fits and execute their held-out predictions on CPU."""
import json
import time

import numpy as np
from PIL import Image, ImageDraw
import torch

from beautystudio.model_store import ROOT, digest
from training.blemish_candidate import FILES, load_detector
from training.data import read_rgb
from training.partial_skin import load
from training.skin_case_folds import make_folds, validate_folds
from training.skin_context import context_window
from training.skin_transfer import DecoderTail, frozen_digest, normalized
from training.train_skin_case_validation import state_digest


def recount(probability, labels):
    assert probability.shape == labels.shape == (384, 384)
    assert probability.dtype == np.float32 and np.isfinite(probability).all()
    assert probability.min() >= 0 and probability.max() <= 1
    counts = {}
    for label, name, hit in ((1, 'candidate_pixels', 'true_positive'), (0, 'retained_pixels', 'false_positive')):
        values = probability[labels == label]
        counts[name] = values.size
        counts[hit] = int(np.count_nonzero(values >= .5))
    unknown = probability[labels == 255]
    counts.update(unknown_pixels=unknown.size,
                  candidate_recall=counts['true_positive'] / counts['candidate_pixels'] if counts['candidate_pixels'] else None,
                  retained_false_positive_rate=counts['false_positive'] / counts['retained_pixels'],
                  unknown_prediction_fraction=float(np.mean(unknown >= .5)) if unknown.size else None)
    return counts


def aggregate(rows):
    counts = {key: sum(row[key] for row in rows) for key in
              ('candidate_pixels', 'retained_pixels', 'unknown_pixels', 'true_positive', 'false_positive')}
    counts.update(candidate_recall=counts['true_positive'] / counts['candidate_pixels'],
                  retained_false_positive_rate=counts['false_positive'] / counts['retained_pixels'],
                  macro_candidate_recall=float(np.mean([row['candidate_recall'] for row in rows if row['candidate_recall'] is not None])),
                  macro_retained_false_positive_rate=float(np.mean([row['retained_false_positive_rate'] for row in rows])))
    return counts


def gates(baseline, selected, rows, limits):
    return {'candidate_recall': selected['candidate_recall'] >= limits['validation_candidate_recall_min'],
            'retained_false_positives': selected['retained_false_positive_rate'] <= limits['validation_retained_false_positive_rate_max'],
            'each_crop_retained_false_positives': max(row['retained_false_positive_rate'] for row in rows) <= limits['each_validation_crop_retained_false_positive_rate_max'],
            'recall_improvement': selected['candidate_recall'] - baseline['candidate_recall'] >= limits['validation_recall_gain_over_baseline_min']}


def overlay(rgb, selected, color):
    result = rgb.copy()
    result[selected] = np.rint(.55 * rgb[selected] + .45 * np.array(color)).astype(np.uint8)
    return result


def main():
    started = time.monotonic()
    folder = ROOT / 'runs/scin-case-held-out-v1'
    report_path = folder / 'report.json'
    report = json.loads(report_path.read_text(encoding='utf-8'))
    plan = report['plan']
    assert report['completed'] and not report['production_enabled']
    assert digest(ROOT / 'data/examples/scin-case-held-out-plan-v1.json') == report['plan_sha256']
    assert digest(ROOT / plan['manifest']) == plan['manifest_sha256']
    assert digest(ROOT / plan['reference_report']) == plan['reference_report_sha256']
    assert make_folds(plan['samples'], plan['split_seed']) == plan['folds']
    validate_folds(plan['samples'], plan['folds'])
    for name, checksum in plan['code_sha256'].items():
        assert digest(ROOT / name) == checksum
    for name, checksum in report['files_sha256'].items():
        assert digest(folder / name) == checksum
    _, loaded = load(ROOT / plan['manifest'], allow_drafts=True)
    samples = {row['id']: (row, rgb, labels) for row, rgb, labels in loaded}
    output = ROOT / '.artifacts/scin-case-held-out-review-v1'
    output.mkdir(exist_ok=False)
    torch.set_num_threads(4)
    model = load_detector(ROOT / plan['model_source']).eval().requires_grad_(False)
    backbone = frozen_digest(model, ('dc_images_1.', 'dc_images_2.'))
    assert backbone == report['backbone_before_after_sha256']
    assert state_digest(DecoderTail(model).state_dict()) == report['initial_tail_sha256']
    expected_schedule = np.random.default_rng(plan['seed']).integers(0, 5, size=(2000, 13), dtype=np.int64)
    rows, galleries, recomputed = [], [], 0
    for fold, body in zip(plan['folds'], report['folds'], strict=True):
        assert body['completed'] and body['fold'] == fold
        assert body['initial_tail_sha256'] == report['initial_tail_sha256']
        part = folder / ('fold-' + str(fold['fold']))
        assert json.loads((part / 'report.json').read_text(encoding='utf-8')) == body
        assert json.loads((part / 'history.json').read_text(encoding='utf-8')) == body['history']
        assert [row['step'] for row in body['history']] == list(range(0, 2001, 100))
        selected = min(body['history'], key=lambda row: row['validation']['balanced_bce'])
        assert selected['step'] == body['selected_step']
        np.testing.assert_array_equal(np.load(part / 'view-schedule.npy', allow_pickle=False), expected_schedule)
        state = torch.load(part / 'selected-tail.pt', map_location='cpu', weights_only=True)
        assert state['architecture'] == 'modelscope-native-context-decoder-v1'
        assert state['base_checkpoint_sha256'] == FILES['joint_20210926.pth'][1]
        assert state['plan_sha256'] == report['plan_sha256']
        assert state['fold'] == fold['fold'] and state['roles'] == fold
        assert state['selected_step'] == body['selected_step']
        tail = DecoderTail(model)
        tail.load_state_dict(state['tail'], strict=True)
        tail.install(model)
        assert frozen_digest(model, ('dc_images_1.', 'dc_images_2.')) == backbone
        gallery = Image.new('RGB', (1536, 420 * 4), '#20252b')
        outer, inner = [], []
        for prediction in body['rows']:
            identifier, role = prediction['id'], prediction['role']
            assert role in ('validation', 'held_out') and identifier in fold[role]
            row, rgb, labels = samples[identifier]
            scores = np.load(part / prediction['file'], allow_pickle=False)
            baseline = np.load(folder / (identifier + '-baseline.npy'), allow_pickle=False)
            assert digest(part / prediction['file']) == prediction['file_sha256']
            assert recount(scores, labels) == prediction['selected']
            assert recount(baseline, labels) == prediction['baseline']
            recomputed += 1
            if role == 'validation':
                inner.append(prediction)
                continue
            outer.append(prediction)
            assert digest(ROOT / row['source_image']) == row['source_image_sha256']
            pixels, _ = context_window(read_rgb(ROOT / row['source_image']), row['origin_xy'], 'source', 192)
            np.testing.assert_array_equal(pixels[192:576, 192:576], rgb)
            begin = time.monotonic()
            with torch.inference_mode():
                cpu = model(normalized(pixels, 'cpu')).sigmoid()[..., 192:576, 192:576].squeeze().numpy()
            seconds = time.monotonic() - begin
            cpu_path = output / (identifier + '-cpu.npy')
            np.save(cpu_path, cpu, allow_pickle=False)
            draft = overlay(overlay(rgb, labels == 0, [0, 240, 220]), labels == 1, [255, 65, 75])
            panels = [('Original: ' + identifier, rgb), ('Draft: candidate / retain', draft),
                      ('Published baseline', overlay(rgb, baseline >= .5, [255, 65, 75])),
                      ('Case-held-out prediction', overlay(rgb, scores >= .5, [255, 65, 75]))]
            comparison = Image.new('RGB', (1536, 420), '#20252b')
            draw = ImageDraw.Draw(comparison)
            for index, (title, values) in enumerate(panels):
                draw.text((384 * index + 10, 10), title, fill='white')
                comparison.paste(Image.fromarray(values), (384 * index, 36))
            image_path = output / (identifier + '-comparison.png')
            comparison.save(image_path)
            gallery.paste(comparison, (0, (len(outer) - 1) * 420))
            rows.append({'id': identifier, 'fold': fold['fold'], 'cpu_seconds': seconds,
                         'cpu_file': cpu_path.name, 'cpu_file_sha256': digest(cpu_path),
                         'cpu_max_probability_difference': float(np.abs(cpu - scores).max()),
                         'cpu_threshold_disagreements': int(np.count_nonzero((cpu >= .5) != (scores >= .5))),
                         'cpu_metrics': recount(cpu, labels), 'cuda_metrics': prediction['selected'],
                         'comparison': image_path.name, 'comparison_sha256': digest(image_path)})
        assert sorted(row['id'] for row in outer) == fold['held_out']
        assert sorted(row['id'] for row in inner) == fold['validation']
        assert aggregate([row['selected'] for row in outer]) == body['held_out_selected']
        assert aggregate([row['baseline'] for row in outer]) == body['held_out_baseline']
        assert gates(body['held_out_baseline'], body['held_out_selected'],
                     [row['selected'] for row in outer], plan['gates']) == body['pilot_gates']
        inner_counts = aggregate([row['selected'] for row in inner])
        for key in ('candidate_pixels', 'retained_pixels', 'unknown_pixels', 'true_positive', 'false_positive'):
            assert inner_counts[key] == selected['validation'][key]
        gallery_path = output / ('fold-' + str(fold['fold']) + '-gallery.png')
        gallery.save(gallery_path)
        galleries.append({'file': gallery_path.name, 'sha256': digest(gallery_path)})
        print(json.dumps({'cpu_completed_fold': fold['fold'], 'cases': len(outer)}), flush=True)
    assert len(rows) == len({row['id'] for row in rows}) == 20 and recomputed == 35
    assert aggregate([row['cuda_metrics'] for row in rows]) == report['pooled_selected']
    assert aggregate([row['baseline'] for row in report['held_out_rows']]) == report['pooled_baseline']
    assert gates(report['pooled_baseline'], report['pooled_selected'],
                 [row['cuda_metrics'] for row in rows], plan['gates']) == report['pilot_gates']
    assert all(report['pilot_gates'].values()) == report['pilot_passed']
    for row in report['held_out_rows']:
        body = report['folds'][row['fold']]
        assert row in body['rows'] and row['role'] == 'held_out'
    result = {'completed': True, 'training_report_sha256': digest(report_path),
              'code_sha256': digest(ROOT / 'scripts/review_skin_case_validation.py'),
              'predictions_recomputed': recomputed, 'cpu_executed_held_out_cases': len(rows),
              'fold_roles_verified': True, 'same_published_initialization_verified': True,
              'inner_only_checkpoint_selection_verified': True, 'same_training_view_schedule': True,
              'baseline': report['pooled_baseline'], 'cuda': report['pooled_selected'],
              'cpu': aggregate([row['cpu_metrics'] for row in rows]), 'gates': report['pilot_gates'],
              'rows': rows, 'galleries': galleries, 'seconds': time.monotonic() - started,
              'expert_verified': False, 'independent_external_test': False, 'photos_retouched': False,
              'production_enabled': False, 'cpu_cuda_equivalence_tolerance_predeclared': False}
    with (ROOT / 'docs/results/scin-case-held-out-v1.json').open('x', encoding='utf-8') as stream:
        json.dump(result, stream, indent=2)
    print(json.dumps({'completed': True, 'cuda': result['cuda'], 'cpu': result['cpu']}))


if __name__ == '__main__':
    main()
