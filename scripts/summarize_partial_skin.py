"""Recompute sparse-mask metrics and verify frozen research/browser evidence."""
import json

import numpy as np

from beautystudio.model_store import ROOT, digest
from training.annotation import AnnotationStore
from training.partial_skin import load
from training.train_partial_skin import metrics, pilot_gates


def summarize():
    run = ROOT/'runs/scin-partial-head-v1'
    report_path = run/'report.json'
    report = json.loads(report_path.read_text(encoding='utf-8'))
    plan_path = ROOT/'data/examples/scin-partial-training-plan-v1.json'
    assert digest(plan_path) == report['plan_sha256']
    for path, checksum in report['code_sha256'].items():
        assert digest(ROOT/path) == checksum
    for name, checksum in report['files_sha256'].items():
        assert digest(run/name) == checksum
    manifest_path = ROOT/report['plan']['manifest']
    assert digest(manifest_path) == report['manifest_sha256']
    _, samples = load(manifest_path, allow_drafts=True)
    rows = {r['id']: r for r in report['rows']}
    counts = {split: {'crops': 0, 'candidate': 0, 'retained': 0, 'unknown': 0} for split in ('train', 'validation')}
    for row, rgb, labels in samples:
        count = counts[row['split']]
        count['crops'] += 1
        for value, key in ((1, 'candidate'), (0, 'retained'), (255, 'unknown')):
            count[key] += int((labels == value).sum())
        for kind in ('baseline', 'selected'):
            probability = np.load(run/(row['id']+'-'+kind+'.npy'), allow_pickle=False)
            assert probability.shape == rgb.shape[:2] and np.isfinite(probability).all()
            assert metrics(probability, labels) == rows[row['id']][kind]
    assert report['backbone_before_sha256'] == report['backbone_after_sha256']
    assert report['trainable_parameters'] == 68
    baseline = report['history'][0]['validation']
    selected = report['selected']['validation']
    validation = [r for r in report['rows'] if r['split'] == 'validation']
    gates = pilot_gates(baseline, selected, [r['selected'] for r in validation], report['plan']['gates'])
    assert gates == report['pilot_gates'] and all(gates.values()) == report['pilot_passed']
    selection = json.loads((ROOT/'data/examples/scin-partial-selection-v1.json').read_text(encoding='utf-8'))
    original = ROOT/selection['source_workspace']
    assert digest(original) == selection['source_workspace_sha256']
    original_revision_count = len(list((original.parent/'annotations').rglob('*.json')))
    assert original_revision_count == 0
    store = AnnotationStore(ROOT/'data/local/scin-partial-review-v1/workspace.json')
    assert len(store.rows) == 9
    assert all(store.get(key)['status'] == 'draft' and store.get(key)['revision'] == 1 for key in store.rows)
    browser_paths = [ROOT/'.artifacts/scin-partial-browser-v1'/part/'verification.json'
                     for part in ('synthetic-check', 'real-read-only')]
    browser = [json.loads(path.read_text(encoding='utf-8')) for path in browser_paths]
    for check in browser:
        assert not check['javascript_errors'] and not check['remote_responses'] and not check['expert_review_performed']
    gallery_path = ROOT/'.artifacts/scin-partial-reports-browser-v1/verification.json'
    gallery = json.loads(gallery_path.read_text(encoding='utf-8'))
    assert all(not row['javascript_errors'] and not row['external_requests'] for row in gallery)
    result = {'protocol': report['protocol'], 'report_sha256': digest(report_path),
              'plan_sha256': digest(plan_path), 'manifest_sha256': digest(manifest_path),
              'seed_sha256': report['seed_sha256'], 'counts': counts,
              'trainable_parameters': 68, 'frozen_backbone_verified': True,
              'device': report['device'], 'seconds': report['seconds'], 'selected_step': report['selected_step'],
              'validation_baseline': baseline, 'validation_selected': selected, 'validation_crops': validation,
              'pilot_gates': gates, 'pilot_passed': report['pilot_passed'], 'cpu_check': report['cpu_check'],
              'expert_verified': False, 'independent_test': False, 'production_enabled': False,
              'reserved_test_pixels_read_in_this_pilot': False,
              'test_history_note': 'This pilot excludes four reserved case images. Earlier proposal work used all 24 SCIN images; this is not a never-exposed independent test claim.',
              'grouping_note': 'Case-only groups; unique-person separation not verified. No identity matching attempted.',
              'original_workspace_unchanged': True, 'original_workspace_revision_count': original_revision_count,
              'separate_review_drafts': 9, 'real_drafts_unchanged_by_browser': True,
              'browser': browser, 'gallery': gallery,
              'browser_sha256': {str(p.relative_to(ROOT)): digest(p) for p in [*browser_paths, gallery_path]},
              'limitation': report['plan']['limitations']}
    destination = ROOT/'docs/results/scin-partial-head-v1.json'
    destination.write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps({'summary': str(destination), 'sha256': digest(destination), 'pilot_passed': result['pilot_passed']}))


if __name__ == '__main__':
    summarize()
