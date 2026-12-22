"""Collect traceable frequency experiments; reconstruction is not a quality gate."""
import argparse
import json
from pathlib import Path

from beautystudio.model_store import ROOT, digest


def summarize(artifacts, output):
    evidence = {}
    def read(relative):
        path = artifacts / relative
        evidence[relative] = digest(path)
        return json.loads(path.read_text(encoding='utf-8-sig'))

    reference = read('frequency-reference-v1/report.json')
    assert reference['strict_state_entries'] == 537 and reference['source_unchanged']
    assert all(r['upstream_port_max_error'] == 0 and max(r['torch_onnx_max_error'],
               r['cpu_directml_max_error']) <= .001 for r in reference['cases'])
    controls = read('frequency-controls-v1/report.json')
    plan = read('frequency-controls-v1/plan.json')
    assert controls['plan_sha256'] == evidence['frequency-controls-v1/plan.json']
    assert len(controls['cases']) == 18
    assert [r['component_gate_passed'] for r in controls['gates']] == [True, False, False]
    for path, checksum in plan['source_hashes'].items():
        assert digest(ROOT / path) == checksum, 'Control implementation changed: ' + path
    reviews = []
    sources = (('frequency-portrait8-v1', 'volumes-smoke-v1/input.png'),
               ('frequency-portrait16-v1', 'rgb16-highres/input.png'),
               ('frequency-second-level02-v1', 'segmentation-fixtures/NHQ202009150002/source.png'))
    for directory, source in sources:
        report = read(directory + '/report.json')
        assert report['source_unchanged'] and digest(artifacts / source) == report['source_sha256']
        assert report['reconstruction_max_error'] == report['outside_support_error'] == 0
        for name, checksum in report['files_sha256'].items():
            assert digest(artifacts / directory / name) == checksum
        reviews.append({'artifact': directory, **report})
    photoshop = []
    for name in ('frequency-ps8-ramp-v6', 'frequency-ps16-ramp-v1', 'frequency-ps16-extremes-v1',
                 'frequency-ps8-portrait-v1', 'frequency-ps16-portrait-v1'):
        report = read(name + '/verification.json')
        assert report['host']['single_undo']
        assert all(r['max_error'] == r['changed_pixels'] == 0 for r in report['reconstruction_states'])
        assert all(r['changed_pixels'] > 0 for r in report['detail_visibility_checks'])
        assert (artifacts / name / 'layers.psd').is_file()
        photoshop.append({'artifact': name, **report})
    browser = read('frequency-browser-v1/verification.json')
    assert sum(r['images_loaded'] for r in browser) == 39
    assert all(not r['javascript_errors'] and not r['external_requests'] for r in browser)
    document_saved = read('frequency-document-saved.json')
    document_protection = read('frequency-document-protection.json')
    assert document_saved['saved_psd_reopened'] and document_saved['saved_composite_max_error'] == 0
    assert document_saved['psd_sha256'] == digest(artifacts / 'frequency-portrait8-v1/editable-study.psd')
    assert all(document_protection[key] for key in ('existing_document_rejected',
               'source_history_unchanged', 'source_layers_unchanged', 'no_psd_created'))
    baseline = read('frequency-review-baseline-v1/manifest.json')
    assert digest(artifacts / 'frequency-review-baseline-v1/review_frequency.py') == baseline['sha256']
    assert all(r['source_hashes']['scripts/review_frequency.py'] == baseline['sha256'] for r in reviews)
    result = {'protocol': 'frequency-research-v1', 'source_revision': 'f59d9d8baca876544abb157524db9fa5b628abd3',
              'runtime': reference, 'controls_plan': plan, 'controls': controls, 'reviews': reviews,
              'photoshop': photoshop, 'browser': browser, 'evidence_sha256': evidence,
              'new_document': {'saved_psd': document_saved, 'already_open_source': document_protection},
              'review_default_change': {'from': .5, 'to': .2, 'baseline': baseline,
                                        'basis': 'Selected on the same six controls; not an independent test.'},
              'training_performed': False, 'new_photos_downloaded': False, 'independent_portraits': 2,
              'professional_quality_verified': False, 'panel_enabled': False,
              'limitations': ['Level 0.2 passed only six analytic controls; not a Beauty benchmark.',
                              'Levels 0.5/0.9 failed the predeclared component gate.',
                              'Exact initial reconstruction does not validate pore/color separation.',
                              'Photoshop 26.9 tested, 22.x not available.',
                              'Undo verified through the preceding document history state, not keyboard shortcut.']}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, allow_nan=False), encoding='utf-8')
    print(json.dumps({'report': str(output), 'photoshop_cases': len(photoshop), 'reviews': len(reviews),
                      'browser_images': 39, 'professional_quality_verified': False}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--artifacts', type=Path, default=ROOT / '.artifacts')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    summarize(args.artifacts, args.output)
