"""Verify native prediction arrays, unchanged labels, convergence and CPU evidence."""
import json

import numpy as np

from beautystudio.model_store import ROOT, digest
from training.annotation import AnnotationStore
from training.partial_skin import load
from training.train_partial_skin import metrics, pilot_gates


def aggregate(rows, kind):
    values = [row[kind] for row in rows if row['split'] == 'validation']
    p, n = sum(r['candidate_pixels'] for r in values), sum(r['retained_pixels'] for r in values)
    return {'candidate_pixels': p, 'retained_pixels': n,
            'true_positive': sum(r['true_positive'] for r in values),
            'false_positive': sum(r['false_positive'] for r in values),
            'candidate_recall': sum(r['true_positive'] for r in values)/p,
            'retained_false_positive_rate': sum(r['false_positive'] for r in values)/n,
            'worst_crop_retained_false_positive_rate': max(r['retained_false_positive_rate'] for r in values)}


def summarize():
    paths = ['scin-linear-convergence-v1', 'scin-linear-expanded-v1',
             'scin-spatial-decoder-v1', 'scin-spatial-decoder-v2']
    baseline_run = ROOT/'runs/scin-partial-head-v1'
    baseline = json.loads((baseline_run/'report.json').read_text(encoding='utf-8'))
    limits = baseline['plan']['gates']
    previous_manifest = ROOT/'data/local/scin-partial-training-v1/manifest.json'
    expanded_manifest = ROOT/'data/local/scin-partial-training-v2/manifest.json'
    assert digest(previous_manifest) == '5b28b754297270e2956b9068729d05fce73dd3e44e402481e17ab6beb69593fc'
    _, old_samples = load(previous_manifest, allow_drafts=True)
    _, new_samples = load(expanded_manifest, allow_drafts=True)
    indexed = {row['id']: (row, rgb, labels) for row, rgb, labels in new_samples}
    for row, rgb, labels in old_samples:
        new_row, new_rgb, new_labels = indexed[row['id']]
        assert row['image_sha256'] == new_row['image_sha256'] and row['labels_sha256'] == new_row['labels_sha256']
        assert row['case_id'] == new_row['case_id'] and row['split'] == new_row['split']
        assert np.array_equal(rgb, new_rgb) and np.array_equal(labels, new_labels)
    counts = {key: {'crops': 0, 'candidate': 0, 'retained': 0, 'unknown': 0} for key in ('train', 'validation')}
    for row, _, labels in new_samples:
        count = counts[row['split']]
        count['crops'] += 1
        for value, key in ((1, 'candidate'), (0, 'retained'), (255, 'unknown')):
            count[key] += int((labels == value).sum())
    original = ROOT/'data/local/scin-acne-annotation-v1/workspace.json'
    assert digest(original) == '432fe4dd2afbc35d2ec4de3e85a924d86adffa15184ee4313a1dee3dc4be3199'
    assert not list((original.parent/'annotations').rglob('*.json'))
    for version, count in (('v1', 9), ('v2', 20)):
        store = AnnotationStore(ROOT/f'data/local/scin-partial-review-{version}/workspace.json')
        assert len(store.rows) == count
        assert all(store.get(key)['status'] == 'draft' and store.get(key)['revision'] == 1 for key in store.rows)
    results = []
    reference_arrays = {r['id']: np.load(baseline_run/(r['id']+'-baseline.npy'), allow_pickle=False)
                        for r, _, _ in old_samples}
    for name in paths:
        folder = ROOT/'runs'/name
        report_path = folder/'report.json'
        report = json.loads(report_path.read_text(encoding='utf-8'))
        for path, checksum in report['code_sha256'].items():
            assert digest(ROOT/path) == checksum
        for path, checksum in report['files_sha256'].items():
            assert digest(folder/path) == checksum
        manifest_path = ROOT/report['plan']['manifest']
        assert digest(manifest_path) == report['manifest_sha256']
        _, samples = load(manifest_path, allow_drafts=True)
        recorded = {row['id']: row for row in report['rows']}
        for row, rgb, labels in samples:
            for kind in ('baseline', 'selected'):
                probability = np.load(folder/(row['id']+'-'+kind+'.npy'), allow_pickle=False)
                assert probability.shape == rgb.shape[:2] and np.isfinite(probability).all()
                assert metrics(probability, labels) == recorded[row['id']][kind]
                if kind == 'baseline':
                    if row['id'] in reference_arrays:
                        assert np.array_equal(probability, reference_arrays[row['id']])
                    else:
                        reference_arrays[row['id']] = probability
        assert report['backbone_before_sha256'] == report['backbone_after_sha256']
        initial, selected = aggregate(report['rows'], 'baseline'), aggregate(report['rows'], 'selected')
        validation = [r['selected'] for r in report['rows'] if r['split'] == 'validation']
        gates = pilot_gates(initial, selected, validation, limits)
        assert gates == report['pilot_gates'] and all(gates.values()) == report['pilot_passed']
        cached = report['selected']['validation']
        results.append({'run': name, 'report_sha256': digest(report_path), 'plan_sha256': report['plan_sha256'],
                        'manifest_sha256': report['manifest_sha256'], 'trainable_parameters': report['trainable_parameters'],
                        'selected_step_or_outer': report.get('selected_step', report.get('selected_outer')),
                        'baseline_validation': initial, 'selected_validation': selected,
                        'cached_vs_full_counts': {key: selected[key]-cached[key] for key in ('true_positive', 'false_positive')},
                        'final_train': report['history'][-1]['train'], 'final_validation': report['history'][-1]['validation'],
                        'converged': report.get('converged'), 'final_gradient_inf_norm': report['history'][-1].get('gradient_inf_norm'),
                        'pilot_gates': gates, 'pilot_passed': report['pilot_passed'], 'seconds': report['seconds']})
    cpu_dir = ROOT/'.artifacts/scin-spatial-decoder-cpu-v2'
    cpu_path = cpu_dir/'report.json'
    cpu = json.loads(cpu_path.read_text(encoding='utf-8'))
    assert cpu['source_report_sha256'] == results[-1]['report_sha256']
    for row in cpu['rows']:
        path = cpu_dir/(row['id']+'-cpu.npy')
        assert digest(path) == row['probability_sha256']
        actual = np.load(path, allow_pickle=False)
        expected = np.load(ROOT/'runs/scin-spatial-decoder-v2'/(row['id']+'-selected.npy'), allow_pickle=False)
        assert float(np.abs(actual-expected).max()) == row['max_probability_difference']
        assert int(np.sum((actual >= .5) != (expected >= .5))) == row['threshold_disagreements']
        assert metrics(actual, indexed[row['id']][2]) == row['cpu_metrics']
    browser_dir = ROOT/'.artifacts/scin-expanded-editor-browser-v1'
    browser = [json.loads((browser_dir/part/'verification.json').read_text(encoding='utf-8'))
               for part in ('synthetic-check', 'real-read-only')]
    assert browser[1]['crops'] == 20 and browser[1]['real_annotations_read_only']
    assert all(not row['javascript_errors'] and not row['remote_responses'] for row in browser)
    gallery_path = ROOT/'.artifacts/scin-transfer-reports-browser-v1/verification.json'
    gallery = json.loads(gallery_path.read_text(encoding='utf-8'))
    assert all(not row['javascript_errors'] and not row['external_requests'] for row in gallery)
    result = {'protocol': 'scin-transfer-comparison-v1', 'previous_report_sha256': digest(baseline_run/'report.json'),
              'previous_manifest_sha256': digest(previous_manifest), 'expanded_manifest_sha256': digest(expanded_manifest),
              'counts': counts, 'previous_nine_images_labels_and_splits_unchanged': True,
              'initial_predictions_identical_across_runs': True, 'original_workspace_revision_count': 0,
              'old_review_drafts': 9, 'new_review_drafts': 20, 'expert_verified': False,
              'independent_test': False, 'production_enabled': False, 'reserved_test_pixels_read_in_this_pilot': False,
              'test_history_note': 'Earlier proposal work used all 24 SCIN images; this is not a never-exposed independent test claim.',
              'grouping_note': 'Source-case grouping only, unique persons not verified; no identity matching attempted.',
              'previous_adam_validation': aggregate(baseline['rows'], 'selected'), 'runs': results,
              'cpu': cpu, 'cpu_report_sha256': digest(cpu_path), 'browser': browser, 'gallery': gallery,
              'gallery_report_sha256': digest(gallery_path)}
    destination = ROOT/'docs/results/scin-transfer-comparison-v1.json'
    destination.write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps({'summary_sha256': digest(destination), 'counts': counts,
                      'selected_validation': [r['selected_validation'] for r in results],
                      'all_pilots_failed': all(not r['pilot_passed'] for r in results)}))


if __name__ == '__main__':
    summarize()
