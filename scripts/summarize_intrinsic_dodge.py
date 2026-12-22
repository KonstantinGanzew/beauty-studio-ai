"""Verify native fields, masks, compositing and measured correction gates from saved pixels."""
import json

import numpy as np

from beautystudio.imaging import composite, load_mask, load_rgb, sample_max
from beautystudio.model_store import ROOT, digest
from beautystudio.photometric import render_rgb
from scripts.benchmark_intrinsic_dodge import mean_rgb8_error


def summarize():
    plan_path = ROOT / 'data/examples/intrinsic-dodge-plan-v1.json'
    plan = json.loads(plan_path.read_text(encoding='utf-8'))
    directory = ROOT / '.artifacts/intrinsic-dodge-v1'
    report_path = directory / 'report.json'
    report = json.loads(report_path.read_text(encoding='utf-8'))
    assert report['completed'] and not report['network_attempts'] and len(report['rows']) == 12
    assert report['plan_sha256'] == digest(plan_path)
    for path, checksum in report['code_sha256'].items():
        assert digest(ROOT / path) == checksum
    for row in report['rows']:
        output = directory / row['id']
        source, _ = load_rgb(output / 'input.png')
        result, _ = load_rgb(output / 'result.png')
        target, _ = load_rgb(output / 'target.png')
        fields = np.load(output / 'fields.npy', allow_pickle=False)
        valid = load_mask(output / 'mask.png', source.shape[:2]) > 0
        protected = load_mask(output / 'protected.png', source.shape[:2]) > 0
        for name, key in (('result.png', 'result_sha256'), ('fields.npy', 'fields_sha256'),
                          ('mask.png', 'mask_sha256'), ('protected.png', 'protected_sha256')):
            assert digest(output / name) == row[key]
        assert np.isfinite(fields).all() and np.abs(fields).max() <= .25
        assert np.array_equal(render_rgb(source, fields, 'dodge_burn', valid, protected), result)
        sample = next(s for s in plan['samples'] if s['id'] == row['sample'])
        variant = next(v for v in sample['variants'] if v['id'] == row['variant'])
        original_dir = ROOT / sample['directory']
        assert digest(original_dir / variant['image']) == row['input_sha256']
        original, _ = load_rgb(original_dir / variant['image'])
        assert np.array_equal(original, source)
        target_variant = next(v for v in sample['variants'] if v['id'] == 'identity') if variant['id'] == 'neutral-shadow' else variant
        assert digest(original_dir / target_variant['image']) == target_variant['image_sha256']
        expected_target, _ = load_rgb(original_dir / target_variant['image'])
        assert np.array_equal(target, expected_target)
        assert digest(original_dir / 'mask.png') == sample['mask_sha256']
        assert digest(original_dir / variant['field']) == variant['field_sha256']
        mask = load_mask(original_dir / 'mask.png', source.shape[:2]) > 0
        field = np.load(original_dir / variant['field'], allow_pickle=False)
        region = (np.max(np.abs(field), axis=-1) > .02) & mask
        unchanged = mask & (np.max(np.abs(field), axis=-1) == 0)
        assert mean_rgb8_error(source, target, region) == row['before_region_mae_rgb8']
        assert mean_rgb8_error(result, target, region) == row['after_region_mae_rgb8']
        assert mean_rgb8_error(result, source, mask) == row['whole_skin_mean_change_rgb8']
        assert mean_rgb8_error(result, source, unchanged) == row['unchanged_skin_mean_change_rgb8']
        assert mean_rgb8_error(result, source, region) == row['control_region_mean_change_rgb8']
        assert np.array_equal(source[~valid | protected], result[~valid | protected])
    native = []
    for name in ('intrinsic-dodge-native8-v1', 'intrinsic-dodge-native16-v1'):
        output = ROOT / '.artifacts' / name
        path = output / 'report.json'
        item = json.loads(path.read_text(encoding='utf-8'))
        assert item['source_unchanged'] and not item['network_attempts']
        for filename, checksum in item['files_sha256'].items():
            assert digest(output / filename) == checksum
        for filename, checksum in item['code_sha256'].items():
            assert digest(ROOT / filename) == checksum
        source, profile = load_rgb(output / 'source.png')
        effect, effect_profile = load_rgb(output / 'effect.png')
        result, result_profile = load_rgb(output / 'result.png')
        assert profile == effect_profile == result_profile
        mask = load_mask(output / 'mask.png', source.shape[:2])
        protected = load_mask(output / 'protected.png', source.shape[:2]) > 0
        fields = np.load(output / 'roi-fields.npy', allow_pickle=False)
        left, top, right, bottom = item['roi_xyxy']
        area = np.s_[top:bottom, left:right]
        assert np.isfinite(fields).all() and np.abs(fields).max() <= .25
        rendered = render_rgb(source[area], fields, 'dodge_burn', mask[area] > 0, protected[area])
        assert np.array_equal(rendered, effect[area])
        assert np.array_equal(composite(source, effect, mask, item['strength']), result)
        assert np.array_equal(composite(source, effect, mask, 0), source)
        assert np.array_equal(composite(source, effect, mask, 1), effect)
        for y in range(0, source.shape[0], 256):
            band = np.s_[y:y+256]
            keep = (mask[band] == 0) | protected[band]
            assert np.array_equal(source[band][keep], result[band][keep])
            assert np.array_equal(source[band][keep], effect[band][keep])
        native.append({'directory': name, 'report_sha256': digest(path), **item,
                       'saved_field_reconstruction_exact': True, 'strength_zero_identity_exact': True,
                       'strength_one_effect_exact': True, 'icc_preserved': True,
                       'sample_max': sample_max(source)})
    browser = []
    for name in ('intrinsic-dodge-browser-v1', 'intrinsic-dodge-native8-browser-v1', 'intrinsic-dodge-native16-browser-v1'):
        path = ROOT / '.artifacts' / name / 'verification.json'
        item = json.loads(path.read_text(encoding='utf-8'))
        assert not item['javascript_errors'] and not item['external_requests']
        expected = (48, 48) if name == 'intrinsic-dodge-browser-v1' else (2, 6)
        assert (item['images_loaded'], item['local_links']) == expected
        browser.append({'directory': name, **item})
    summary = {'protocol': plan['protocol'], 'plan_sha256': digest(plan_path),
               'report_sha256': digest(report_path), 'correction_study': report, 'native_previews': native,
               'browser': browser, 'methods_passed': report['passed_by_method'],
               'independent_test_photographs': 0, 'expert_targets': 0,
               'production_enabled': False, 'professional_quality_verified': False,
               'photoshop_2021_runtime_verified': False, 'new_photoshop_processing_test': False}
    path = ROOT / 'docs/results/intrinsic-dodge-v1.json'
    path.write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(json.dumps({'summary_sha256': digest(path), 'methods_passed': summary['methods_passed'],
                      'native_files': len(native), 'browser_images': sum(r['images_loaded'] for r in browser)}))


if __name__ == '__main__':
    summarize()
