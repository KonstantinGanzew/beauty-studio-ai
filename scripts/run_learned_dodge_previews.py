"""Execute the predefined native cases sequentially, with verified reuse after interruption."""
import json
import os
import subprocess
import sys

from beautystudio.model_store import ROOT, digest


def run():
    plan_path = ROOT/'data/examples/learned-dodge-native-plan-v1.json'
    plan = json.loads(plan_path.read_text(encoding='utf-8'))
    for path, checksum in plan['code_sha256'].items():
        if digest(ROOT/path) != checksum:
            raise ValueError('Frozen preview source changed: '+path)
    if digest(ROOT/'models/manifest.json') != plan['base_model_manifest_sha256']:
        raise ValueError('Base neural model manifest changed.')
    report_path = ROOT/'.artifacts/learned-dodge-native-sequence-v1.json'
    sequence = {'plan_sha256': digest(plan_path), 'completed': False, 'cases': []}
    options = {'cwd': ROOT, 'check': True}
    if os.name == 'nt':
        options['creationflags'] = subprocess.CREATE_NO_WINDOW
    for case in plan['cases']:
        source = ROOT/case['input']
        if digest(source) != case['input_sha256']:
            raise ValueError('Frozen portrait changed.')
        output = ROOT/'.artifacts'/case['id']
        print(json.dumps({'running': case['id'], 'device': case['device'], 'precision': case['precision']}), flush=True)
        if not output.exists():
            subprocess.run([sys.executable, str(ROOT/'scripts/review_learned_dodge.py'),
                            '--input', str(source), '--output', str(output), '--variant', case['variant'],
                            '--device', case['device'], '--precision', case['precision'],
                            '--strength', str(case['strength'])], **options)
        if not (output/'report.json').is_file() or not (output/'index.html').is_file():
            raise ValueError('Partial native output requires inspection before any retry: '+case['id'])
        native = json.loads((output/'report.json').read_text(encoding='utf-8'))
        if (native['source_sha256'] != case['input_sha256'] or native['variant'] != case['variant']
                or native['requested_device'] != case['device'] or native['requested_precision'] != case['precision']
                or native['strength'] != case['strength'] or not native['source_unchanged']):
            raise ValueError('Existing native preview does not match the fixed case.')
        for filename, checksum in native['files_sha256'].items():
            if digest(output/filename) != checksum:
                raise ValueError('Existing native output changed.')
        browser = ROOT/'.artifacts'/(case['id']+'-browser')
        if not browser.exists():
            subprocess.run([sys.executable, str(ROOT/'scripts/test_intrinsic_browser.py'),
                            '--directory', str(output), '--output', str(browser),
                            '--expected-images', '2', '--expected-links', '7'], **options)
        checked = json.loads((browser/'verification.json').read_text(encoding='utf-8'))
        if (checked['images_loaded'] != 2 or checked['local_links'] != 7
                or checked['javascript_errors'] or checked['external_requests']):
            raise ValueError('Native browser verification failed.')
        sequence['cases'].append({'id': case['id'], 'report_sha256': digest(output/'report.json'),
                                  'browser_sha256': digest(browser/'verification.json'),
                                  'html_sha256': digest(output/'index.html')})
        report_path.write_text(json.dumps(sequence, indent=2), encoding='utf-8')
    sequence['completed'] = True
    report_path.write_text(json.dumps(sequence, indent=2), encoding='utf-8')
    print(json.dumps({'completed_native_cases': len(sequence['cases']), 'sequence_sha256': digest(report_path)}), flush=True)


if __name__ == '__main__':
    run()
