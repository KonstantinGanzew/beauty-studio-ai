"""Exercise partial-skin edits on synthetic pixels; real drafts stay read-only."""
import argparse
import json
from pathlib import Path
import secrets
import socket
import threading
import time
from urllib.parse import urlsplit

import numpy as np
from PIL import Image
from playwright.sync_api import expect, sync_playwright
import uvicorn

from beautystudio.model_store import digest
from training.annotate import create_app
from training.annotation import AnnotationStore, decode_runs
from training.partial_skin import export, load, prepare


def synthetic_workspace(output):
    output.mkdir(parents=True, exist_ok=False)
    (output/'SCIN.txt').write_text('Synthetic fixture only; no clinical pixels.', encoding='utf-8')
    rows, marks = [], []
    for index, split in enumerate(('train', 'validation')):
        path = output/(split+'.png')
        Image.fromarray(np.full((128, 128, 3), 110+index*20, np.uint8)).save(path)
        rows.append({'id': split, 'case_id': split, 'split': split, 'image': path.name,
                     'image_sha256': digest(path), 'size': 128})
        marks.append({'id': split, 'candidate_circles': [[10, 10, 2]], 'retain_circles': [],
                      'retain_rectangles': [[40, 40, 45, 45]], 'note': 'Synthetic fixture.'})
    source, seed = output/'source.json', output/'seed.json'
    source.write_text(json.dumps({'kind': 'partial-skin-source-pilot', 'samples': rows,
                                  'dataset': {'id': 'synthetic-browser-only', 'license': 'CC0'},
                                  'license_file': 'SCIN.txt', 'license_sha256': digest(output/'SCIN.txt')}), encoding='utf-8')
    seed.write_text(json.dumps({'kind': 'partial-skin-seed', 'status': 'assistant-draft',
                                'expert_verified': False, 'source_manifest_sha256': digest(source),
                                'samples': marks}), encoding='utf-8')
    return prepare(source, seed, output/'review')


def check(workspace, output, exercise=False):
    store = AnnotationStore(workspace)
    if store.manifest.get('task') != 'partial-skin-defects':
        raise ValueError('Expected partial skin task.')
    if exercise and store.manifest['dataset']['id'] != 'synthetic-browser-only':
        raise ValueError('Automated edits restricted to this generated synthetic fixture.')
    before = {str(p.relative_to(store.root)): digest(p) for p in store.annotations.rglob('*.json')}
    token = secrets.token_urlsafe(32)
    listener = socket.socket()
    listener.bind(('127.0.0.1', 0))
    base = f'http://127.0.0.1:{listener.getsockname()[1]}'
    server = uvicorn.Server(uvicorn.Config(create_app(store, token), log_level='warning', access_log=False))
    thread = threading.Thread(target=lambda: server.run(sockets=[listener]), daemon=True)
    thread.start()
    deadline = time.monotonic()+10
    while not server.started:
        if not thread.is_alive() or time.monotonic() > deadline:
            raise RuntimeError('Editor did not start.')
        time.sleep(.05)
    errors, external, remote = [], [], []
    output.mkdir(parents=True, exist_ok=False)
    try:
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(channel='msedge', headless=True)
            page = browser.new_page(viewport={'width': 1320, 'height': 1000})
            page.add_init_script('sessionStorage.setItem("annotationToken", '+json.dumps(token)+');')
            page.on('pageerror', lambda error: errors.append(str(error).replace(token, '[redacted]')))
            page.on('response', lambda response: remote.append(urlsplit(response.url).netloc)
                    if response.url.startswith(('http:', 'https:')) and not response.url.startswith(base+'/') else None)

            def boundary(route):
                if route.request.url.startswith(('http:', 'https:')) and not route.request.url.startswith(base+'/'):
                    external.append({'host': urlsplit(route.request.url).netloc, 'type': route.request.resource_type})
                    route.abort()
                else:
                    route.continue_()

            page.route('**/*', boundary)
            page.goto(base+'/')
            expect(page.locator('#saveDraft')).to_be_enabled(timeout=30000)
            expect(page.locator('#taskTitle')).to_contain_text('Кожа')
            expect(page.locator('#statistics')).to_contain_text('неизвестно')
            expect(page.locator('#statistics')).to_contain_text('кандидат')
            expect(page.locator('#negative')).not_to_be_visible()
            expect(page.locator('#imageSelect option')).to_have_count(len(store.rows))
            page.locator('#zoom').select_option('4' if exercise else '1')
            if exercise:
                def click_native(x, y):
                    rect = page.locator('#mask').bounding_box()
                    page.mouse.click(rect['x']+x/128*rect['width'], rect['y']+y/128*rect['height'])
                page.locator('#tool').select_option('1')
                click_native(80, 80)
                page.locator('#tool').select_option('2')
                click_native(90, 90)
                page.locator('#undo').click()
                page.locator('#redo').click()
                page.locator('#tool').select_option('0')
                click_native(80, 80)
                page.locator('#saveDraft').click()
                expect(page.locator('#status')).to_contain_text('Сохранено локально')
                state = store.get('train')
                labels = decode_runs(state['runs'], 128, 128)
                assert labels[80, 80] == 0 and labels[90, 90] == 2 and state['status'] == 'draft'
                for index in range(2):
                    page.locator('#imageSelect').select_option(str(index))
                    expect(page.locator('#saveReviewed')).to_be_enabled()
                    page.locator('#reviewer').fill('automated-synthetic-fixture')
                    page.locator('#complete').check()
                    page.locator('#saveReviewed').click()
                    expect(page.locator('#status')).to_contain_text('Сохранено локально · Завершено')
                _, restored = load(export(workspace, output/'reviewed-synthetic'))
                assert restored[0][2][80, 80] == 255 and restored[0][2][90, 90] == 0
            else:
                for index in range(len(store.rows)):
                    page.locator('#imageSelect').select_option(str(index))
                    expect(page.locator('#saveDraft')).to_be_enabled()
                    expect(page.locator('#photo')).to_have_js_property('complete', True)
                assert all(store.get(key)['status'] == 'draft' for key in store.rows)
            page.screenshot(path=str(output/'editor.png'))
            browser.close()
    finally:
        server.should_exit = True
        thread.join(timeout=10)
        listener.close()
        if thread.is_alive():
            raise RuntimeError('Editor test server did not exit.')
    after = {str(p.relative_to(store.root)): digest(p) for p in store.annotations.rglob('*.json')}
    if not exercise and before != after:
        raise ValueError('Real draft revisions changed during read-only inspection.')
    if errors or remote:
        raise ValueError('Browser script error or external response.')
    result = {'task': 'partial-skin-defects', 'crops': len(store.rows),
              'synthetic_edits_exercised': exercise, 'real_annotations_read_only': not exercise,
              'javascript_errors': errors, 'blocked_external_attempts': external,
              'remote_responses': remote, 'expert_review_performed': False}
    (output/'verification.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps(result))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workspace', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    synthetic = synthetic_workspace(args.output/'synthetic')
    check(synthetic, args.output/'synthetic-check', exercise=True)
    check(args.workspace, args.output/'real-read-only')
