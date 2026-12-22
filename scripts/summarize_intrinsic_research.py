"""Recompute reported intrinsic diagnostics from saved, hash-checked linear arrays."""
import json

import numpy as np

from beautystudio.imaging import load_mask
from beautystudio.model_store import ROOT, digest
from training.intrinsic_controls import response_metrics


def summarize():
    plan_path = ROOT / 'data/examples/intrinsic-controls-plan-v1.json'
    plan = json.loads(plan_path.read_text(encoding='utf-8'))
    directory = ROOT / '.artifacts/marigold-controls-v1'
    report_path = directory / 'report.json'
    report = json.loads(report_path.read_text(encoding='utf-8'))
    assert report['completed'] and report['plan_sha256'] == digest(plan_path)
    assert not report['network_attempts'] and len(report['rows']) == 6
    for path, checksum in report['code_sha256'].items():
        assert digest(ROOT / path) == checksum
    actual = {r['id']: r for r in report['rows']}
    for sample in plan['samples']:
        source = ROOT / sample['directory']
        assert digest(source / 'mask.png') == sample['mask_sha256']
        mask = load_mask(source / 'mask.png', (768, 768)) > 0
        baseline = None
        for variant in sample['variants']:
            row = actual[sample['id'] + '-' + variant['id']]
            path = directory / row['id'] / 'components.npy'
            assert digest(path) == row['components_sha256']
            components = np.load(path, allow_pickle=False)
            assert components.shape == (3, 768, 768, 3) and np.isfinite(components).all()
            for key in ('image', 'field'):
                assert digest(source / variant[key]) == variant[key + '_sha256']
            if variant['id'] == 'identity':
                baseline = components
            else:
                field = np.load(source / variant['field'], allow_pickle=False)
                assert response_metrics(baseline, components, field, mask, variant['id']) == row['response']
    repeat_path = directory / report['rows'][0]['id'] / 'repeat.npy'
    assert digest(repeat_path) == report['rows'][0]['repeat']['sha256']
    first = np.load(directory / report['rows'][0]['id'] / 'components.npy', allow_pickle=False)
    assert np.array_equal(first, np.load(repeat_path, allow_pickle=False))
    cpu_directory = ROOT / '.artifacts/marigold-cpu-v1'
    cpu = json.loads((cpu_directory / 'report.json').read_text(encoding='utf-8'))
    assert cpu['plan_sha256'] == digest(plan_path) and not cpu['network_attempts']
    for row in cpu['rows']:
        assert digest(cpu_directory / (row['kind'] + '.npy')) == row['sha256']
    fallback = np.load(cpu_directory / 'forced-fallback.npy', allow_pickle=False)
    for kind in ('cuda', 'cpu-repeat', 'cpu-fresh'):
        array = np.load(cpu_directory / (kind + '.npy'), allow_pickle=False)
        delta = np.abs(array - fallback)
        expected = cpu['comparisons'][kind + '_vs_fallback']
        assert expected['bit_exact'] == bool(not np.any(delta))
        assert expected['max_abs_error'] == float(delta.max())
        assert expected['mean_abs_error'] == float(delta.mean())
    browser_path = ROOT / '.artifacts/marigold-browser-v1/verification.json'
    browser = json.loads(browser_path.read_text(encoding='utf-8'))
    assert browser['images_loaded'] == 30 and not browser['javascript_errors'] and not browser['external_requests']
    noise_path = ROOT / '.artifacts/marigold-noise-v1.json'
    noise = json.loads(noise_path.read_text(encoding='utf-8'))
    assert noise['global_cpu_rng_unchanged'] and not noise['full_model_shared_latents_parity_tested']
    image_runs = []
    for name in ('marigold-image8-v1', 'marigold-image16-v1'):
        path = ROOT / '.artifacts' / name / 'report.json'
        item = json.loads(path.read_text(encoding='utf-8'))
        assert item['source_unchanged'] and not item['network_attempts'] and not item['is_retouch_result']
        assert digest(path.parent / 'components.npy') == item['components_sha256']
        image_runs.append({'name': name, 'report_sha256': digest(path), **item})
    result = {'protocol': plan['protocol'], 'plan_sha256': digest(plan_path),
              'report_sha256': digest(report_path), 'code_sha256': report['code_sha256'],
              'license_audit_sha256': digest(ROOT / 'data/examples/marigold-license-audit-v1.json'),
              'versions': report['versions'], 'rows': report['rows'],
              'diagnostic_passed': sum(r['response']['passes_diagnostic'] for r in report['rows'] if 'response' in r),
              'diagnostic_total': 4, 'all_diagnostic_gates_pass': report['all_diagnostic_gates_pass'],
              'cuda_peak_allocated_bytes': report['cuda_peak_allocated_bytes'],
              'cpu_report_sha256': digest(cpu_directory / 'report.json'), 'cpu': cpu,
              'browser': browser, 'image_analysis': image_runs,
              'noise_probe_sha256': digest(noise_path), 'noise_probe': noise,
              'source_photographs': 2, 'expert_targets': 0, 'training_performed': False,
              'production_enabled': False, 'model_weights_redistributed': False,
              'commercial_distribution_clearance_claimed': False, 'photoshop_2021_runtime_verified': False}
    path = ROOT / 'docs/results/intrinsic-research-v1.json'
    path.write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps({'summary_sha256': digest(path), 'diagnostic_passed': result['diagnostic_passed'],
                      'cpu': cpu['comparisons'], 'browser_images': browser['images_loaded']}))


if __name__ == '__main__':
    summarize()
