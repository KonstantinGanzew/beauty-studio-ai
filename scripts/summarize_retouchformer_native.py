"""Collect checked native-image, CPU fallback and Photoshop research evidence."""
import argparse
import json
from pathlib import Path

from beautystudio.model_store import ROOT, digest


def checked_json(path):
    report = json.loads(path.read_text(encoding='utf-8'))
    for name, checksum in report.get('files_sha256', {}).items():
        candidate = (path.parent / name).resolve()
        if not candidate.is_relative_to(path.parent.resolve()) or digest(candidate) != checksum:
            raise ValueError('Saved report artifact changed: '+name)
    for name, checksum in report.get('source_hashes', {}).items():
        if digest(ROOT / name) != checksum:
            raise ValueError('Research implementation changed after inference: '+name)
    return report


def summarize(output):
    if output.exists():
        raise ValueError('Use a new summary path.')
    plan_path = ROOT / 'data/examples/retouchformer-full-image-plan-v1.json'
    plan = json.loads(plan_path.read_text(encoding='utf-8'))
    rows = []
    for sample in plan['samples']:
        directory = ROOT / sample['output']
        report = checked_json(directory / 'report.json')
        if (digest(ROOT / sample['input']) != sample['sha256'] or report['source_sha256'] != sample['sha256']
                or report['dtype'] != sample['dtype'] or report['shape'] != [*sample['size_wh'][::-1], 3]
                or report['catalog_sha256'] != plan['catalog_sha256']
                or report['network_attempts'] or report['outside_mask_max_error'] or report['protected_max_error']
                or not report['source_unchanged'] or not report['profile_preserved']
                or not report['saved_effect_mask_reconstruction_exact']
                or report['mask_origin']['region'] != plan['processing']['region']
                or report['mask_origin']['threshold'] != plan['processing']['skin_threshold']
                or report['training_performed'] or report['production_enabled']):
            raise ValueError('Full-image review does not satisfy its frozen engineering plan.')
        for key in ('strength', 'tile_size', 'stride'):
            if report['inference'][key] != plan['processing'][key]:
                raise ValueError('Full-image processing differs from the plan.')
        if [crop['origin_xy'] for crop in report['crops']] != sample['crops_xy']:
            raise ValueError('Review crop selection changed.')
        rows.append({'id': sample['id'], 'report_sha256': digest(directory / 'report.json'), **report})
    fallback_path = ROOT / '.artifacts/retouchformer-native-fallback-v2/report.json'
    fallback = checked_json(fallback_path)
    failed_path = ROOT / '.artifacts/retouchformer-native-fallback-v1/failure.json'
    failed = json.loads(failed_path.read_text(encoding='utf-8'))
    if (fallback['forced_cuda_failures'] != 1 or fallback['real_cpu_calls'] != 2
            or fallback['normalized_max_difference'] != 0 or fallback['network_attempts']
            or fallback['final_device'] != 'cpu' or not fallback['output_has_non_rgb8_steps']):
        raise ValueError('Actual native CPU fallback probe failed.')
    photoshop = []
    for name in ('retouchformer-ps8-v1', 'retouchformer-ps16-v1'):
        path = ROOT / '.artifacts' / name / 'verification.json'
        report = checked_json(path)
        host = json.loads((path.parent / 'host-report.json').read_text(encoding='utf-8'))
        if digest(Path(host['output'])) != report['psd_sha256']:
            raise ValueError('Saved editable PSD changed.')
        if (not report['editable_mask'] or not report['single_history_entry']
                or report['outside_mask_max_error_against_ps_baseline'] or report['opacity_zero_max_error']
                or report['undo_max_error'] or not report['source_unchanged']):
            raise ValueError('Photoshop mask/history preservation failed.')
        photoshop.append({'report_sha256': digest(path), **report})
    browser_path = ROOT / '.artifacts/retouchformer-native-browser-v1/verification.json'
    browser = json.loads(browser_path.read_text(encoding='utf-8'))
    if (len(browser) != 3 or sum(row['images_loaded'] for row in browser) != 15
            or sum(row['local_links'] for row in browser) != 18
            or any(row['javascript_errors'] or row['external_requests'] for row in browser)):
        raise ValueError('Browser review failed.')
    guard_path = ROOT / '.artifacts/retouchformer-open-guard-v1.json'
    guard = json.loads(guard_path.read_text(encoding='utf-8'))
    if not all(guard[key] for key in ('rejected', 'source_unchanged', 'document_count_unchanged', 'output_not_created')):
        raise ValueError('Open-input document guard failed.')
    reopened_path = ROOT / '.artifacts/retouchformer-psd-reopen-v1.json'
    reopened = json.loads(reopened_path.read_text(encoding='utf-8'))
    if len(reopened['runs']) != 2 or any(row['max_error'] or row['layers'] != 2 or not row['has_mask'] for row in reopened['runs']):
        raise ValueError('Saved PSD did not retain the rendered result and editable mask.')
    for row, name in zip(reopened['runs'], ('retouchformer-ps8-v1', 'retouchformer-ps16-v1')):
        if digest(ROOT / '.artifacts' / name / 'reopened.png') != row['reopened_png_sha256']:
            raise ValueError('Reopened PSD export changed.')
    result = {'protocol': 'retouchformer-native-summary-v1', 'version': '0.28.0',
              'plan_sha256': digest(plan_path), 'full_image_runs': rows,
              'fallback_report_sha256': digest(fallback_path), 'fallback': fallback,
              'earlier_fallback_failure_sha256': digest(failed_path), 'earlier_fallback_failure': failed,
              'photoshop_runs': photoshop, 'browser_report_sha256': digest(browser_path), 'browser': browser,
              'open_input_guard_report_sha256': digest(guard_path), 'open_input_guard': guard,
              'psd_reopen_report_sha256': digest(reopened_path), 'psd_reopen': reopened,
              'training_performed': False, 'new_photographs_acquired': False, 'reserved_test_inferred': False,
              'photoshop_2021_verified': False, 'professional_quality_verified': False, 'production_enabled': False,
              'limitations': ['Two existing photographs and one RGB16 derivative with synthetic low bits; not three independent portraits or a RAW evaluation.',
                              'Face-trained reference model applied to skin including hands; no professional clean targets, no real blemish-removal or pore-preservation quality score.',
                              'Weighted patch disagreement is descriptive; no validated visible-seam acceptance threshold.',
                              'RGB16 Photoshop PNG conversion is 15+1 bit and differs from Python uint16 values.',
                              'The first fallback repeat gate failed without saved arrays. The instrumented repeat passed exactly, but the original failure cause and magnitude remain unknown; cross-run determinism is not established.',
                              'Reference source redistribution permission remains unconfirmed; original code and weights excluded from the source ZIP.']}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, allow_nan=False), encoding='utf-8')
    print(json.dumps({'summary': str(output), 'sha256': digest(output), 'full_images': len(rows),
                      'photoshop_runs': len(photoshop), 'browser_images': 15, 'production_enabled': False}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    summarize(parser.parse_args().output)
