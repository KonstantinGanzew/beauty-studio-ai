"""Rebuild all synthetic inputs and independently verify body candidate outputs."""
import json

import cv2
import numpy as np
from PIL import Image

from beautystudio.model_store import ROOT, digest
from training.data import read_rgb
from training.photometric_pairs import corrupt
from training.skin_context import context_window


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def rgb(path):
    with Image.open(path) as image:
        return np.array(image.convert('RGB'))


def counts(source, target, result, mask):
    delta = np.abs(result.astype(np.int32) - source)
    return {'before_mae_rgb8': float(np.abs(source.astype(np.int32) - target)[mask].mean()),
            'after_mae_rgb8': float(np.abs(result.astype(np.int32) - target)[mask].mean()),
            'editable_mean_change_rgb8': float(delta[mask].mean()),
            'editable_max_change_rgb8': int(delta[mask].max()),
            'outside_max_change_rgb8': int(delta[~mask].max(initial=0))}


def aggregate(records, limits):
    changed = [row for row in records if row['variant'] != 'identity']
    controls = [row for row in records if row['variant'] == 'identity']
    result = {'correction_count': len(changed), 'identity_count': len(controls),
              'correction_before_rgb8': float(np.mean([row['before_mae_rgb8'] for row in changed])),
              'correction_after_rgb8': float(np.mean([row['after_mae_rgb8'] for row in changed])),
              'identity_mean_change_rgb8': float(np.mean([row['editable_mean_change_rgb8'] for row in controls])),
              'identity_worst_mean_change_rgb8': max(row['editable_mean_change_rgb8'] for row in controls),
              'outside_max_change_rgb8': max(row['outside_max_change_rgb8'] for row in records)}
    result['improvement'] = 1 - result['correction_after_rgb8'] / result['correction_before_rgb8']
    result['gates'] = {'correction': result['improvement'] >= limits['correction_improvement_min'],
                       'identity_mean': result['identity_mean_change_rgb8'] <= limits['identity_mean_change_max_rgb8'],
                       'identity_worst': result['identity_worst_mean_change_rgb8'] <= limits['identity_worst_mean_change_max_rgb8'],
                       'outside': result['outside_max_change_rgb8'] == limits['outside_max_change_rgb8']}
    result['passed'] = all(result['gates'].values())
    return result


def main():
    folder = ROOT / 'runs/body-photometric-v2'
    report_path = folder / 'report.json'
    report = read(report_path)
    plan = report['plan']
    assert report['completed'] and not report['production_enabled'] and not report['new_training']
    assert digest(ROOT / 'data/examples/body-photometric-plan-v2.json') == report['plan_sha256']
    for key in ('catalog', 'manifest', 'semantic_report'):
        assert digest(ROOT / plan[key]) == plan[key + '_sha256']
    for name, checksum in plan['code_sha256'].items():
        assert digest(ROOT / name) == checksum
    cases, pairs = {}, 0
    for case in plan['cases']:
        data = ROOT / plan['data'] / case['id']
        for name, checksum in case['files_sha256'].items():
            assert digest(data / name) == checksum
        assert digest(ROOT / case['source_image']) == case['source_image_sha256']
        target, geometry = context_window(read_rgb(ROOT / case['source_image']), case['origin_xy'], 'source', 64)
        assert geometry == case['geometry']
        np.testing.assert_array_equal(target, rgb(data / 'target.png'))
        maps_path = (ROOT / plan['semantic_report']).parent / (case['id'] + '-maps.npz')
        assert digest(maps_path) == case['body_map_sha256']
        with np.load(maps_path, allow_pickle=False) as archive:
            body = archive['body'] >= .55
        body = cv2.erode(body.astype(np.uint8), np.ones((5, 5), np.uint8), borderType=cv2.BORDER_CONSTANT, borderValue=0) > 0
        mask = np.pad(body, ((64, 64), (64, 64)), constant_values=False)
        with Image.open(data / 'mask.png') as image:
            np.testing.assert_array_equal(mask, np.array(image) > 0)
        for item in case['inputs']:
            parameters = item['parameters']
            expected, info = corrupt(target, mask, item['module'], parameters['seed'], parameters['sign'])
            assert info == parameters
            np.testing.assert_array_equal(expected, rgb(data / item['file']))
            np.testing.assert_array_equal(expected[~mask], target[~mask])
            pairs += 1
        cases[case['id']] = (data, target, mask)
    verified = {}
    for name, body in report['models'].items():
        part = folder / name
        for filename, checksum in body['files_sha256'].items():
            assert digest(part / filename) == checksum
        rows, cpu_rows, maximum = [], [], 0.
        assert len(body['rows']) == 3 * len(cases)
        assert len({(row['id'], row['variant']) for row in body['rows']}) == len(body['rows'])
        assert {(row['id'], row['variant']) for row in body['rows']} == {(identifier, variant) for identifier in cases for variant in plan['variants']}
        for row in body['rows']:
            data, target, mask = cases[row['id']]
            source = rgb(data / row['input'])
            prefix = part / (row['id'] + '-' + row['variant'])
            raw = np.load(str(prefix) + '-raw.npy', allow_pickle=False)
            cpu_raw = np.load(str(prefix) + '-cpu-raw.npy', allow_pickle=False)
            for value in (raw, cpu_raw):
                assert value.shape == (512, 512, 3) and value.dtype == np.float32 and np.isfinite(value).all()
            actual_max = float(np.abs(raw - cpu_raw).max())
            assert actual_max == row['cpu_gpu_max_endpoint_difference']
            maximum = max(maximum, actual_max)
            for values, expected, records, is_cpu in ((raw, row, rows, False), (cpu_raw, row['cpu'], cpu_rows, True)):
                result = source.copy()
                result[mask] = np.rint(np.clip(values[mask], 0, 1).astype(np.float64) * 255).astype(np.uint8)
                if not is_cpu:
                    np.testing.assert_array_equal(result, rgb(str(prefix) + '-result.png'))
                observed = counts(source, target, result, mask)
                for key, value in observed.items():
                    assert value == expected[key]
                records.append({'id': row['id'], 'variant': row['variant'], **observed})
        assert aggregate(rows, plan['gates']) == body['summary']
        assert aggregate(cpu_rows, plan['gates']) == body['cpu_summary']
        assert maximum == body['cpu_gpu_max_endpoint_difference']
        assert (maximum <= plan['cpu_gpu_max_absolute_tolerance']) == body['numerical_tolerance_passed']
        verified[name] = {'summary': body['summary'], 'cpu_summary': body['cpu_summary'],
                          'predictions_recomputed': len(rows), 'cpu_predictions_recomputed': len(cpu_rows),
                          'cpu_gpu_max_endpoint_difference': maximum,
                          'numerical_tolerance_passed': body['numerical_tolerance_passed'],
                          'zero_mask_max_difference': body['zero_mask_max_difference'],
                          'controlled_failure_cpu_difference': body['controlled_failure_cpu_difference'],
                          'profile_provider_events': body['profile_provider_events']}
    result = {'completed': True, 'report_sha256': digest(report_path),
              'code_sha256': digest(ROOT / 'scripts/review_body_photometric.py'),
              'native_inputs_rebuilt': len(cases), 'synthetic_pairs_rebuilt': pairs, 'models': verified,
              'production_enabled': False, 'professional_quality_verified': False, 'reserved_test_pixels_read': False}
    with (ROOT / 'docs/results/body-photometric-v2.json').open('x', encoding='utf-8') as stream:
        json.dump(result, stream, indent=2)
    print(json.dumps(result))


if __name__ == '__main__':
    main()
