"""Recalculate semantic-mask losses from the saved maps and original sparse labels."""
import json

import numpy as np

from beautystudio.model_store import ROOT, digest
from training.partial_skin import load


def main():
    folder = ROOT / 'runs/scin-semantic-restrictions-v1'
    report_path = folder / 'report.json'
    report = json.loads(report_path.read_text(encoding='utf-8'))
    plan = report['plan']
    assert report['completed'] and not report['production_enabled']
    assert digest(ROOT / 'data/examples/scin-semantic-restrictions-plan-v1.json') == report['plan_sha256']
    for collection in ('code_sha256', 'assets_sha256'):
        for path, checksum in plan[collection].items():
            assert digest(ROOT / path) == checksum
    for path, checksum in report['files_sha256'].items():
        assert digest(folder / path) == checksum
    source_path = ROOT / plan['source_report']
    assert digest(source_path) == plan['source_report_sha256']
    previous = json.loads(source_path.read_text(encoding='utf-8'))
    assert digest(ROOT / plan['manifest']) == plan['manifest_sha256']
    _, samples = load(ROOT / plan['manifest'], allow_drafts=True)
    totals = {split: {name: dict(candidate_pixels=0, retained_pixels=0, unknown_pixels=0,
                                 true_positive=0, false_positive=0) for name in plan['variants']}
              for split in ('train', 'validation')}
    for row, _, labels in samples:
        assert digest(ROOT / row['source_image']) == row['source_image_sha256']
        saved = next(record for record in report['rows'] if record['id'] == row['id'])
        maps_path = folder / saved['maps_file']
        assert digest(maps_path) == saved['maps_sha256']
        with np.load(maps_path, allow_pickle=False) as archive:
            assert set(archive.files) == {'skin', 'body', 'face', 'hair'}
            maps = {name: archive[name] for name in archive.files}
        assert all(array.shape == (384, 384) and array.dtype == np.float32
                   and np.isfinite(array).all() and array.min() >= 0 and array.max() <= 1
                   for array in maps.values())
        name = row['id'] + '-selected.npy'
        assert digest(source_path.parent / name) == previous['files_sha256'][name]
        scores = np.load(source_path.parent / name, allow_pickle=False)
        raw = scores >= .5
        allowed = {'detector': np.ones_like(raw), 'skin': maps['skin'] >= .55,
                   'hair': maps['hair'] < .5,
                   'skin_hair': (maps['skin'] >= .55) & (maps['hair'] < .5),
                   'detail_hair': ((maps['face'] >= .55) | (maps['body'] >= .55)) & (maps['hair'] < .5)}
        for variant, permitted in allowed.items():
            selected = raw & permitted
            measured = {'candidate_pixels': int(np.sum(labels == 1)),
                        'retained_pixels': int(np.sum(labels == 0)), 'unknown_pixels': int(np.sum(labels == 255)),
                        'true_positive': int(np.sum(selected[labels == 1])),
                        'false_positive': int(np.sum(selected[labels == 0]))}
            for key, value in measured.items():
                assert saved['metrics'][variant][key] == value
                totals[row['split']][variant][key] += value
            assert saved['removed'][variant]['candidate_pixels'] == int(np.sum((raw & ~permitted)[labels == 1]))
            assert saved['removed'][variant]['retained_pixels'] == int(np.sum((raw & ~permitted)[labels == 0]))
    for split, variants in totals.items():
        for name, result in variants.items():
            result['candidate_recall'] = result['true_positive'] / result['candidate_pixels']
            result['retained_false_positive_rate'] = result['false_positive'] / result['retained_pixels']
            assert result == report['aggregates'][split][name]
    result = {'completed': True, 'source_report_sha256': digest(report_path),
              'plan_sha256': report['plan_sha256'], 'code_sha256': digest(ROOT / 'scripts/review_skin_semantics.py'),
              'crops_recomputed': len(samples), 'native_shape': [384, 384],
              'recomputed': totals, 'pilot_gates': report['pilot_gates'],
              'seconds_of_original_run': report['seconds'], 'cpu_inference_executed': True,
              'neural_inference_repeated_by_reviewer': False,
              'threshold_search_performed': False, 'photographs_retouched': False,
              'all_saved_semantic_arrays_finite_and_bounded': True,
              'source_photographs_and_draft_labels_unchanged': True,
              'expert_verified': False, 'independent_test': False, 'production_enabled': False,
              'interpretation': 'Hair-only removes 19 of 1389 known validation false positives. Skin removes all 1389 but also 81 of 511 true-positive pixels. Detailed face+body+hair loses 295 of 511. No variant reaches required recall; unknown areas are not evaluated as ground truth.',
              'visual_review': {'images': [row['comparison'] for row in report['rows'] if 'comparison' in row],
                                'observation': 'Skin clipping removes a marked neck candidate and texture together. Detailed face+body clipping removes all three neck candidate cores. Hair-only leaves broad texture selection. The two other crops still have unlabelled predictions whose correctness cannot be scored.'}}
    target = ROOT / 'docs/results/scin-semantic-restrictions-v1.json'
    with target.open('x', encoding='utf-8') as stream:
        json.dump(result, stream, indent=2)
    print(json.dumps({'completed': True, 'crops_recomputed': len(samples),
                      'validation': totals['validation'], 'result': target.relative_to(ROOT).as_posix()}))


if __name__ == '__main__':
    main()
