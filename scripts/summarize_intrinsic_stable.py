"""Verify precision, all seeds, median outputs and the updated local analysis command."""
import hashlib
import json

import numpy as np

from beautystudio.imaging import load_mask
from beautystudio.model_store import ROOT, digest
from training.intrinsic_controls import response_metrics


def checked_array(path, checksum):
    assert digest(path) == checksum
    result = np.load(path, allow_pickle=False)
    assert result.dtype == np.float32 and np.isfinite(result).all()
    return result


def summarize():
    plan_path = ROOT / 'data/examples/intrinsic-stable-plan-v1.json'
    plan = json.loads(plan_path.read_text(encoding='utf-8'))
    numeric_root = ROOT / '.artifacts/marigold-precision-v2'
    numeric_path = numeric_root / 'report.json'
    numeric = json.loads(numeric_path.read_text(encoding='utf-8'))
    controls_root = ROOT / '.artifacts/marigold-stable-controls-v1'
    controls_path = controls_root / 'report.json'
    controls = json.loads(controls_path.read_text(encoding='utf-8'))
    for report in (numeric, controls):
        assert report['completed'] and not report['network_attempts']
        assert report['plan_sha256'] == digest(plan_path)
        for path, checksum in report['code_sha256'].items():
            assert digest(ROOT / path) == checksum
    noise = checked_array(numeric_root / 'initial-latents.npy', numeric['initial_latents_sha256'])
    assert np.array_equal(noise, noise.astype(np.float16).astype(np.float32))
    noise_sha = hashlib.sha256(noise.tobytes()).hexdigest()
    arrays = {}
    for row in numeric['rows']:
        assert row['noise']['float32_sha256'] == noise_sha
        assert row['global_cpu_rng_unchanged'] and row['global_cuda_rng_unchanged'] and row['backend_flags_restored']
        arrays[row['kind']] = checked_array(numeric_root / (row['kind'] + '.npy'), row['sha256'])
    assert set(arrays) == set(plan['numerical']['modes'])
    assert np.array_equal(arrays['cuda-half'], arrays['cuda-half-repeat'])
    for kind in ('cuda-half', 'cpu-repeat', 'cuda-float32', 'fresh-cpu'):
        delta = np.abs(arrays[kind] - arrays['forced-cpu'])
        recorded = numeric['comparisons'][kind + '_vs_forced_cpu']
        assert recorded['bit_exact'] == bool(not np.any(delta))
        assert recorded['max_abs_error'] == float(delta.max())
        assert recorded['mean_abs_error'] == float(delta.mean())
    assert np.array_equal(arrays['forced-cpu'], arrays['fresh-cpu'])
    assert np.array_equal(arrays['forced-cpu'], arrays['cpu-repeat'])
    rows = {r['id']: r for r in controls['rows']}
    assert len(rows) == 6
    counts = {str(seed): 0 for seed in plan['controls']['seeds']}
    median_count = 0
    for sample in plan['samples']:
        source = ROOT / sample['directory']
        assert digest(source / 'mask.png') == sample['mask_sha256']
        mask = load_mask(source / 'mask.png', (768, 768)) > 0
        baselines = {}
        for variant in sample['variants']:
            row = rows[sample['id'] + '-' + variant['id']]
            assert [r['seed'] for r in row['seeds']] == plan['controls']['seeds']
            target = controls_root / row['id']
            for key in ('image', 'field'):
                assert digest(source / variant[key]) == variant[key + '_sha256']
            field = np.load(source / variant['field'], allow_pickle=False)
            predictions = []
            for item in row['seeds']:
                assert item['device'] == 'cuda' and item['fallback'] is None
                components = checked_array(target / f"seed-{item['seed']}.npy", item['components_sha256'])
                assert components.shape == (3, 768, 768, 3)
                predictions.append(components)
                if variant['id'] == 'identity':
                    baselines[item['seed']] = components
                else:
                    response = response_metrics(baselines[item['seed']], components, field, mask, variant['id'])
                    assert response == item['response']
                    counts[str(item['seed'])] += response['passes_diagnostic']
            median = checked_array(target / 'median.npy', row['median_sha256'])
            assert np.array_equal(np.median(np.stack(predictions), axis=0), median)
            if variant['id'] == 'identity':
                baselines['median'] = median
            else:
                response = response_metrics(baselines['median'], median, field, mask, variant['id'])
                assert response == row['median_response']
                median_count += response['passes_diagnostic']
    assert counts == controls['passed_by_seed'] and median_count == controls['passed_by_median']
    browser_path = ROOT / '.artifacts/marigold-stable-browser-v1/verification.json'
    browser = json.loads(browser_path.read_text(encoding='utf-8'))
    assert browser['images_loaded'] == 30 and not browser['javascript_errors'] and not browser['external_requests']
    analyses = []
    for directory, source in (
            ('marigold-stable-image8-v1', '.artifacts/photometric-highres/validation/source.png'),
            ('marigold-stable-image16-v1', '.artifacts/rgb16-highres/input.png')):
        path = ROOT / '.artifacts' / directory / 'report.json'
        record = json.loads(path.read_text(encoding='utf-8'))
        assert record['source_unchanged'] and record['source_sha256'] == digest(ROOT / source)
        assert not record['network_attempts'] and not record['is_retouch_result']
        for filename, checksum in record['code_sha256'].items():
            assert digest(ROOT / filename) == checksum
        components = checked_array(path.parent / 'components.npy', record['components_sha256'])
        assert components.shape == (3, 480, 768, 3)
        analyses.append({'directory': directory, 'report_sha256': digest(path), **record})
    previous_path = ROOT / '.artifacts/marigold-cpu-v1/report.json'
    previous = json.loads(previous_path.read_text(encoding='utf-8'))
    assert previous['input_sha256'] == numeric['input_sha256']
    result = {'protocol': plan['protocol'], 'plan_sha256': digest(plan_path),
              'precision_report_sha256': digest(numeric_path), 'precision': numeric,
              'controls_report_sha256': digest(controls_path), 'controls': controls,
              'legacy_precision_report_sha256': digest(previous_path),
              'legacy_comparison': previous['comparisons']['cuda_vs_fallback'],
              'failed_initial_attempt': '.artifacts/marigold-precision-v1/failure.json',
              'failed_initial_attempt_sha256': digest(ROOT / '.artifacts/marigold-precision-v1/failure.json'),
              'browser': browser, 'image_analysis': analyses,
              'source_portraits': 2, 'new_independent_portraits': 0, 'training_performed': False,
              'production_enabled': False, 'professional_quality_claim_allowed': False,
              'model_weights_redistributed': False, 'commercial_distribution_clearance_claimed': False,
              'photoshop_2021_runtime_verified': False}
    destination = ROOT / 'docs/results/intrinsic-stable-v1.json'
    destination.write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps({'summary_sha256': digest(destination), 'passed_by_seed': counts,
                      'passed_by_median': median_count, 'precision_comparisons': numeric['comparisons']}))


if __name__ == '__main__':
    summarize()
