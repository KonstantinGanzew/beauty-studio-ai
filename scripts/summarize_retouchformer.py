"""Verify saved reference results and collect their limited, measured conclusions."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from beautystudio.model_store import ROOT, digest
from scripts.benchmark_retouchformer import mean_error
from training.retouchformer_reference import CATALOG


def summarize(output):
    if output.exists():
        raise ValueError('Use a new report path.')
    artifacts = ROOT / '.artifacts'
    reviews = []
    pairs = [('retouchformer-controls-v1', 'retouchformer-controls-v2', 'retouchformer-control-plan-v1.json'),
             ('retouchformer-native-controls-v1', 'retouchformer-native-controls-v2', 'retouchformer-native-plan-v1.json')]
    for previous, name, plan_name in pairs:
        directory = artifacts / name
        report_path = directory / 'report.json'
        report = json.loads(report_path.read_text(encoding='utf-8'))
        baseline = json.loads((artifacts / previous / 'report.json').read_text(encoding='utf-8'))
        plan_path = ROOT / 'data/examples' / plan_name
        plan = json.loads(plan_path.read_text(encoding='utf-8'))
        assert report['plan_sha256'] == digest(plan_path) and report['catalog_sha256'] == digest(CATALOG)
        assert all(digest(ROOT / path) == checksum for path, checksum in report['source_hashes'].items())
        assert not report['network_attempts'] and not report['test_inference_used'] and report['optimizer_steps'] == 0
        expected = {(sample['subject_id'], variant) for sample in plan['samples'] for variant in plan['variants']}
        assert {(row['subject_id'], row['variant']) for row in report['rows']} == expected
        assert len(report['rows']) == len(expected) == len(baseline['rows'])
        for row, old in zip(report['rows'], baseline['rows']):
            assert row['files'] == old['files'] and row['subject_id'] == old['subject_id'] and row['variant'] == old['variant']
            folder = directory / row['directory']
            for filename, checksum in row['files'].items():
                path = (folder / filename).resolve()
                assert path.is_relative_to(directory.resolve()) and digest(path) == checksum
            images = {key: np.asarray(Image.open(folder / (key+'.png'))) for key in ('target', 'input', 'applied', 'introduced', 'skin')}
            changed, skin = images['introduced'] > 127, images['skin'] > 127
            np.testing.assert_array_equal(changed, np.any(images['input'] != images['target'], axis=2))
            np.testing.assert_array_equal(images['applied'][~skin], images['input'][~skin])
            for key, first, second, mask in (
                    ('introduced_mae_before', 'input', 'target', changed),
                    ('introduced_mae_after', 'applied', 'target', changed),
                    ('mean_skin_rgb8_change', 'applied', 'input', skin)):
                assert abs(mean_error(images[first], images[second], mask)-row[key]) < 1e-6
        identities = [row['mean_skin_rgb8_change'] for row in report['rows'] if row['variant'] == 'identity']
        gains = [row['introduced_error_reduction'] for row in report['rows'] if row['variant'] != 'identity']
        assert abs(float(np.mean(gains))-report['mean_introduced_error_reduction']) < 1e-12
        assert abs(float(np.mean(identities))-report['mean_identity_skin_rgb8_change']) < 1e-12
        reviews.append({'report': name, 'report_sha256': digest(report_path), 'plan': plan_name,
                        'comparison_sha256': digest(directory / 'comparison.png'),
                        'previous_pixel_outputs_equal': True, 'results': report})
    runtime_path = artifacts / 'retouchformer-runtime-v2/report.json'
    runtime = json.loads(runtime_path.read_text(encoding='utf-8'))
    assert runtime['catalog_sha256'] == digest(CATALOG) and not runtime['network_attempts']
    assert runtime['source_unchanged'] and not runtime['quality_evaluated']
    assert all(digest(ROOT / path) == checksum for path, checksum in runtime['source_hashes'].items())
    arrays = {}
    for row in runtime['records']:
        for suffix, key in (('png', 'image_sha256'), ('npy', 'tensor_sha256')):
            assert digest(runtime_path.parent / f"{row['device']}.{suffix}") == row[key]
        arrays[row['device']] = np.load(runtime_path.parent / f"{row['device']}.npy", allow_pickle=False)
    assert float(np.abs(arrays['cpu']-arrays['cuda']).max()) == runtime['comparison']['raw_max_difference']
    browser_path = artifacts / 'retouchformer-browser-v1/verification.json'
    browser = json.loads(browser_path.read_text(encoding='utf-8'))
    assert {row['report'] for row in browser} == {row[1] for row in pairs}
    assert sum(row['images_loaded'] for row in browser) == 72
    assert all(not row['javascript_errors'] and not row['external_requests'] for row in browser)
    result = {'protocol': 'retouchformer-research-summary-v1', 'catalog_sha256': digest(CATALOG),
              'reviews': reviews, 'runtime': runtime, 'runtime_report_sha256': digest(runtime_path),
              'browser': browser, 'browser_report_sha256': digest(browser_path),
              'source_sha256': digest(Path(__file__)), 'new_training_photos_downloaded': False,
              'optimizer_steps': 0, 'production_enabled': False, 'professional_quality_verified': False,
              'reference_source_redistribution_permission_confirmed': False,
              'limitation': 'Synthetic controls and one numerical runtime comparison; not independent professional Beauty validation.'}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, allow_nan=False), encoding='utf-8')
    print(json.dumps({'reviews': len(reviews), 'cases': sum(len(row['results']['rows']) for row in reviews),
                      'source_photos': sum(row['results']['subjects'] for row in reviews), 'production_enabled': False}))
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    summarize(args.output)
