"""Verify native fields, source precision, masks and complete CPU/GPU render differences."""
import json

import cv2
import numpy as np
import torch

from beautystudio.faces import rasterize_features
from beautystudio.imaging import composite, load_mask, load_rgb, sample_max
from beautystudio.model_store import ROOT, digest
from beautystudio.photometric import render_rgb
from training.intrinsic_features import dense_field, features
from training.intrinsic_field_candidate import IntrinsicFieldCandidate


def compare_results(first_path, second_path):
    first, _ = load_rgb(first_path/'result.png')
    second, _ = load_rgb(second_path/'result.png')
    maximum, total, changed = 0, 0, 0
    for y in range(0, first.shape[0], 256):
        delta = np.abs(first[y:y+256].astype(np.int32)-second[y:y+256].astype(np.int32))
        maximum = max(maximum, int(delta.max()))
        total += int(delta.sum())
        changed += int(np.any(delta != 0, axis=-1).sum())
    first_mask = load_mask(first_path/'mask.png', first.shape[:2])
    second_mask = load_mask(second_path/'mask.png', first.shape[:2])
    return {'max_sample_error': maximum, 'mean_sample_error': total/first.size,
            'changed_pixels': changed, 'masks_exactly_equal': bool(np.array_equal(first_mask, second_mask))}


def verify():
    torch.set_num_threads(2)
    plan_path = ROOT/'data/examples/learned-dodge-native-plan-v1.json'
    plan = json.loads(plan_path.read_text(encoding='utf-8'))
    for path, checksum in plan['code_sha256'].items():
        assert digest(ROOT/path) == checksum
    sequence_path = ROOT/'.artifacts/learned-dodge-native-sequence-v1.json'
    sequence = json.loads(sequence_path.read_text(encoding='utf-8'))
    assert sequence['completed'] and sequence['plan_sha256'] == digest(plan_path)
    indexed = {row['id']: row for row in sequence['cases']}
    assert len(indexed) == len(sequence['cases']) == len(plan['cases']) == 6
    records = []
    for case in plan['cases']:
        output = ROOT/'.artifacts'/case['id']
        path = output/'report.json'
        item = json.loads(path.read_text(encoding='utf-8'))
        assert digest(path) == indexed[case['id']]['report_sha256']
        assert digest(output/'index.html') == indexed[case['id']]['html_sha256']
        assert digest(ROOT/case['input']) == case['input_sha256'] == item['source_sha256']
        assert item['source_unchanged'] and not item['network_attempts']
        assert item['base_model_manifest_sha256'] == plan['base_model_manifest_sha256']
        assert item['decoder']['plan_sha256'] == plan['training_plan_sha256']
        for filename, checksum in item['files_sha256'].items():
            assert digest(output/filename) == checksum
        for filename, checksum in item['code_sha256'].items():
            assert digest(ROOT/filename) == checksum
        original, original_profile = load_rgb(ROOT/case['input'])
        source, profile = load_rgb(output/'source.png')
        effect, effect_profile = load_rgb(output/'effect.png')
        result, result_profile = load_rgb(output/'result.png')
        assert np.array_equal(source, original) and source.dtype == effect.dtype == result.dtype
        assert original_profile == profile == effect_profile == result_profile
        assert sample_max(source) == (255 if case['depth'] == 8 else 65535)
        mask = load_mask(output/'mask.png', source.shape[:2])
        protected = load_mask(output/'protected.png', source.shape[:2]) > 0
        landmarks = np.load(output/'face-landmarks.npy', allow_pickle=False)
        assert np.array_equal(rasterize_features(source.shape[:2], [landmarks[:, :2]], .015).mask > 0, protected)
        points = landmarks[:, :2]*[source.shape[1], source.shape[0]]
        low, high = points.min(0), points.max(0)
        side, center = max(high-low)*1.35, (low+high)*.5
        expected_left, expected_top = np.maximum(np.floor(center-side*.5), 0).astype(int)
        expected_right, expected_bottom = np.minimum(np.ceil(center+side*.5), [source.shape[1], source.shape[0]]).astype(int)
        left, top, right, bottom = item['roi_xyxy']
        assert [left, top, right, bottom] == [expected_left, expected_top, expected_right, expected_bottom]
        assert 0 <= left < right <= source.shape[1] and 0 <= top < bottom <= source.shape[0]
        area = np.s_[top:bottom, left:right]
        crop = source[area]
        analysis, analysis_profile = load_rgb(output/'analysis-source.png')
        factor = min(1., 384/max(crop.shape[:2]))
        expected = cv2.resize(crop, (round(crop.shape[1]*factor), round(crop.shape[0]*factor)), interpolation=cv2.INTER_AREA)
        assert np.array_equal(analysis, expected) and analysis_profile == profile
        analysis_mask = load_mask(output/'analysis-mask.png', analysis.shape[:2]) > 0
        expected_mask = cv2.resize(analysis_mask.astype(np.uint8), (right-left, bottom-top), interpolation=cv2.INTER_NEAREST) > 0
        expected_mask &= ~protected[area]
        assert np.array_equal(mask[area] > 0, expected_mask) and np.count_nonzero(mask) == np.count_nonzero(expected_mask)
        components = np.load(output/'analysis-components.npy', allow_pickle=False)
        encoded = np.load(output/'analysis-features.npy', allow_pickle=False)
        assert np.array_equal(features(analysis, components, analysis_mask), encoded)
        coarse = np.load(output/'decoder-field.npy', allow_pickle=False)
        fields = np.load(output/'roi-fields.npy', allow_pickle=False)
        expected_fields = dense_field(coarse, crop.shape[:2])
        expected_fields[~expected_mask] = 0
        assert np.array_equal(fields, expected_fields)
        assert np.array_equal(effect[area], render_rgb(crop, fields, 'dodge_burn', expected_mask, protected[area]))
        assert np.array_equal(result, composite(source, effect, mask, case['strength']))
        assert np.array_equal(source, composite(source, effect, mask, 0))
        assert np.array_equal(effect, composite(source, effect, mask, 1))
        for y in range(0, source.shape[0], 256):
            band = np.s_[y:y+256]
            keep = (mask[band] == 0) | protected[band]
            assert np.array_equal(source[band][keep], result[band][keep])
            assert np.array_equal(source[band][keep], effect[band][keep])
        candidate = IntrinsicFieldCandidate(ROOT/'runs/intrinsic-field-learning-v1', case['variant'], 'cpu')
        reproduced = candidate.predict(encoded)
        candidate.close()
        decoder_error = float(np.abs(reproduced-coarse).max())
        assert np.allclose(reproduced, coarse, atol=1e-4, rtol=1e-4)
        browser_path = ROOT/'.artifacts'/(case['id']+'-browser')/'verification.json'
        assert digest(browser_path) == indexed[case['id']]['browser_sha256']
        browser = json.loads(browser_path.read_text(encoding='utf-8'))
        assert browser['images_loaded'] == 2 and browser['local_links'] == 7
        assert not browser['javascript_errors'] and not browser['external_requests']
        records.append({'id': case['id'], 'report_sha256': digest(path), **item,
                        'source_pixels_and_icc_exact': True, 'saved_features_recomputed_exactly': True,
                        'native_field_and_composite_exact': True, 'strength_zero_and_one_exact': True,
                        'cpu_decoder_reload_max_field_error': decoder_error, 'browser': browser,
                        'rgb16_source_has_sub8bit_samples': bool(np.any(source % 257)) if case['depth'] == 16 else None,
                        'rgb16_result_has_sub8bit_samples': bool(np.any(result % 257)) if case['depth'] == 16 else None})
    root = ROOT/'.artifacts'
    comparisons = {'cuda_half_vs_cpu': compare_results(root/'learned-dodge-intrinsic8-v1', root/'learned-dodge-intrinsic8-cpu-v1'),
                   'cuda_float32_vs_cpu': compare_results(root/'learned-dodge-intrinsic8-cuda-float32-v1', root/'learned-dodge-intrinsic8-cpu-v1')}
    result = {'protocol': plan['protocol'], 'plan_sha256': digest(plan_path),
              'sequence_sha256': digest(sequence_path), 'cases': records, 'full_pipeline_comparisons': comparisons,
              'underlying_photographs': 1, 'source_files': 2, 'new_marigold_inference_calls': 12,
              'browser_images': 12, 'professional_quality_verified': False, 'production_enabled': False,
              'photoshop_2021_runtime_verified': False, 'new_photoshop_processing_test': False,
              'forced_cpu_run_is_not_injected_full_pipeline_gpu_failure': True}
    output = ROOT/'docs/results/learned-dodge-native-v1.json'
    with output.open('x', encoding='utf-8') as stream:
        json.dump(result, stream, indent=2)
    print(json.dumps({'summary_sha256': digest(output), 'native_cases': len(records), 'comparisons': comparisons}))


if __name__ == '__main__':
    verify()
