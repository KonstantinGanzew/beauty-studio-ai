"""Independent count/threshold review of the frozen consensus experiment; no new model fit."""
from fractions import Fraction
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from beautystudio.model_store import ROOT, digest
from training.partial_skin import load
from scripts.review_skin_case_validation import aggregate, gates, overlay


def recount(probability, labels, threshold):
    selected = probability >= threshold if threshold is not None else np.zeros(labels.shape, bool)
    p, n, unknown = labels == 1, labels == 0, labels == 255
    counts = {'candidate_pixels': int(p.sum()), 'retained_pixels': int(n.sum()),
              'unknown_pixels': int(unknown.sum()),
              'true_positive': int(np.count_nonzero(selected & p)),
              'false_positive': int(np.count_nonzero(selected & n))}
    counts.update(candidate_recall=counts['true_positive'] / counts['candidate_pixels'] if p.any() else None,
                  retained_false_positive_rate=counts['false_positive'] / counts['retained_pixels'] if n.any() else None,
                  unknown_prediction_fraction=float(selected[unknown].mean()) if unknown.any() else None)
    return counts, selected


def threshold_by_enumeration(negative_groups, pooled_max, each_max):
    joined = np.sort(np.concatenate(negative_groups))
    possible = np.unique(np.r_[np.float32(0), np.nextafter(np.unique(joined), np.float32(np.inf))])
    possible = possible[possible <= 1]
    valid = np.ones(possible.shape, bool)
    for group, rate in [(joined, pooled_max), *((value, each_max) for value in negative_groups)]:
        fraction = Fraction(str(rate))
        budget = len(group) * fraction.numerator // fraction.denominator
        counts = len(group) - np.searchsorted(np.sort(group), possible, side='left')
        valid &= counts <= budget
    return float(possible[valid][0]) if valid.any() else None


def main():
    folder = ROOT / 'runs/scin-threshold-consensus-v1'
    path = folder / 'report.json'
    report = json.loads(path.read_text(encoding='utf-8'))
    plan = report['plan']
    assert digest(ROOT / 'data/examples/scin-threshold-consensus-plan-v1.json') == report['plan_sha256']
    assert report['completed'] and not report['production_enabled'] and report['new_training_steps'] == 0
    for name, checksum in plan['code_sha256'].items():
        assert digest(ROOT / name) == checksum
    for name, checksum in report['files_sha256'].items():
        assert digest(folder / name) == checksum
    previous_path = ROOT / plan['previous_report']
    assert digest(previous_path) == plan['previous_report_sha256']
    previous = json.loads(previous_path.read_text(encoding='utf-8'))
    _, loaded = load(ROOT / previous['plan']['manifest'], allow_drafts=True)
    samples = {row['id']: (rgb, labels) for row, rgb, labels in loaded}
    output = ROOT / '.artifacts/scin-threshold-consensus-review-v1'
    output.mkdir(exist_ok=False)
    predictions, galleries, known_decision_differences = {}, [], []
    cpu_max, identity_max = 0., 0.
    for body, old_body in zip(report['folds'], previous['folds'], strict=True):
        fold = body['fold']
        assert fold == old_body['fold'] and body['selected_step'] == old_body['selected_step']
        part = folder / ('fold-' + str(fold['fold']))
        selected = json.loads((part / 'thresholds.json').read_text(encoding='utf-8'))
        assert selected['roles'] == fold and selected['calibration_ids'] == fold['validation']
        assert selected['held_out_inference_started'] is False
        for role in ('validation', 'held_out'):
            for identifier in fold[role]:
                for device in ('cuda', 'cpu'):
                    with np.load(part / (identifier + '-' + device + '.npz'), allow_pickle=False) as archive:
                        maps = {key: archive[key] for key in archive.files}
                    assert set(maps) == {'identity', 'flip_horizontal', 'rotate90', 'mean3'}
                    for array in maps.values():
                        assert array.shape == (384, 384) and array.dtype == np.float32
                        assert np.isfinite(array).all() and 0 <= array.min() <= array.max() <= 1
                    expected = ((maps['identity'].astype(np.float64) + maps['flip_horizontal']
                                 + maps['rotate90']) / 3).astype(np.float32)
                    np.testing.assert_array_equal(maps['mean3'], expected)
                    predictions[(fold['fold'], identifier, device)] = maps
                gpu, cpu = [predictions[(fold['fold'], identifier, device)] for device in ('cuda', 'cpu')]
                differences = {name: float(np.abs(gpu[name] - cpu[name]).max()) for name in maps}
                comparison = next(row for row in body['comparisons'] if row['id'] == identifier and row['role'] == role)
                assert comparison['cpu_max_difference'] == differences
                cpu_max = max(cpu_max, *differences.values())
                old_row = next(row for row in old_body['rows'] if row['id'] == identifier and row['role'] == role)
                old_file = previous_path.parent / part.name / old_row['file']
                assert digest(old_file) == old_row['file_sha256']
                difference = float(np.abs(gpu['identity'] - np.load(old_file, allow_pickle=False)).max())
                assert difference == comparison['identity_reproduction_max']
                identity_max = max(identity_max, difference)
        for variant in ('identity', 'mean3'):
            negatives = [predictions[(fold['fold'], identifier, 'cuda')][variant][samples[identifier][1] == 0]
                         for identifier in fold['validation']]
            threshold = threshold_by_enumeration(negatives, plan['calibration_pooled_max'], plan['calibration_each_max'])
            assert threshold == selected['thresholds'][variant] == body['thresholds'][variant]
        gallery = Image.new('RGB', (384 * 6, 420 * 4), '#20252b')
        draw = ImageDraw.Draw(gallery)
        for row_index, identifier in enumerate(fold['held_out']):
            rgb, labels = samples[identifier]
            draft = overlay(overlay(rgb, labels == 0, [0, 240, 220]), labels == 1, [255, 65, 75])
            panels = [('Source: ' + identifier, rgb), ('Draft: candidate / retain', draft)]
            maps = predictions[(fold['fold'], identifier, 'cuda')]
            for policy in plan['policies']:
                variant, mode = policy.split('_')
                threshold = .5 if mode == 'fixed' else body['thresholds'][variant]
                _, marked = recount(maps[variant], labels, threshold)
                title = policy + ': ' + ('abstain' if threshold is None else f'{threshold:.5f}')
                panels.append((title, overlay(rgb, marked, [255, 65, 75])))
            for column, (title, pixels) in enumerate(panels):
                draw.text((column * 384 + 8, row_index * 420 + 10), title, fill='white')
                gallery.paste(Image.fromarray(pixels), (column * 384, row_index * 420 + 36))
        destination = output / (part.name + '-gallery.png')
        gallery.save(destination)
        galleries.append({'file': destination.name, 'sha256': digest(destination)})
    for row in report['rows']:
        maps = predictions[(row['fold'], row['id'], row['device'])]
        variant, mode = row['policy'].split('_')
        expected_threshold = .5 if mode == 'fixed' else report['folds'][row['fold']]['thresholds'][variant]
        assert row['threshold'] == expected_threshold
        labels = samples[row['id']][1]
        counts, mask = recount(maps[variant], labels, row['threshold'])
        assert counts == row['counts']
        if row['device'] == 'cpu':
            gpu = predictions[(row['fold'], row['id'], 'cuda')][variant]
            _, reference_mask = recount(gpu, labels, row['threshold'])
            difference = mask != reference_mask
            assert int(difference.sum()) == row['threshold_decision_differences']
            if row['role'] == 'held_out':
                known_decision_differences.append({'id': row['id'], 'policy': row['policy'],
                                                   'all_pixels': int(difference.sum()),
                                                   'known_pixels': int(np.count_nonzero(difference & (labels != 255)))})
    assert len(report['rows']) == 280 and len(predictions) == 70
    summaries = {}
    for device in ('cuda', 'cpu'):
        summaries[device] = {}
        for policy in plan['policies']:
            selected = [row['counts'] for row in report['rows']
                        if row['device'] == device and row['policy'] == policy and row['role'] == 'held_out']
            pooled = aggregate(selected)
            checks = gates(previous['pooled_baseline'], pooled, selected, plan['gates'])
            summaries[device][policy] = {'pooled': pooled, 'gates': checks, 'passed': all(checks.values())}
    assert summaries == report['summaries']
    assert cpu_max == report['cpu_max_difference'] and identity_max == report['identity_reproduction_max']
    assert report['cpu_probability_tolerance_passed'] == (cpu_max <= plan['cpu_probability_tolerance'])
    review = {'completed': True, 'inference_report_sha256': digest(path),
              'reviewer_sha256': digest(Path(__file__)), 'thresholds_recomputed': 10,
              'map_arrays_verified': 280, 'metric_rows_recomputed': 280,
              'summaries': summaries, 'cpu_max_difference': cpu_max,
              'cpu_probability_tolerance_passed': report['cpu_probability_tolerance_passed'],
              'cpu_known_decision_differences': known_decision_differences,
              'identity_reproduction_max': identity_max, 'galleries': galleries,
              'production_enabled': False, 'expert_verified': False, 'independent_external_test': False}
    with (output / 'report.json').open('x', encoding='utf-8') as stream:
        json.dump(review, stream, indent=2)
    print(json.dumps({'completed': True, 'metric_rows_recomputed': 280, 'thresholds_recomputed': 10,
                      'cpu_max_difference': cpu_max, 'summaries': summaries['cuda']}), flush=True)


if __name__ == '__main__':
    main()
