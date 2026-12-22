"""Exercise vessel annotation on synthetic pixels; inspect real drafts read-only."""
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
from training.vessel_annotations import load_patches
from training.vessel_workspace import export_annotations, prepare


def synthetic_workspace(output):
    output.mkdir(parents=True, exist_ok=False)
    samples, patches = [], []
    for index, split in enumerate(('train', 'val')):
        path = output / f'{split}.png'
        Image.fromarray(np.full((128, 128, 3), 110 + index * 20, np.uint8)).save(path)
        sha = digest(path)
        samples.append({'id': split, 'source_group': split, 'split': split, 'image': path.name,
                        'width': 128, 'height': 128, 'image_sha256': sha, 'original_sha256': sha})
        patches.append({'id': split, 'source_id': split, 'split': split, 'bounds': [0, 0, 128, 128],
                        'source_original_sha256': sha, 'source_image_sha256': sha,
                        'positive_strokes': [{'points': [[10, 10], [10, 20]], 'radius': 1}],
                        'negative_polygons': [[[40, 40], [45, 40], [45, 45], [40, 45]]],
                        'author': 'Synthetic browser fixture', 'license': 'CC0',
                        'source_page': 'https://example.invalid/fixture', 'license_url': 'https://example.invalid/terms'})
    manifest, annotations = output / 'manifest.json', output / 'annotations.json'
    manifest.write_text(json.dumps({'kind': 'eye-vessel-source-pilot', 'samples': samples}), encoding='utf-8')
    annotations.write_text(json.dumps({'kind': 'partial-eye-vessel-annotations', 'format_version': 1,
                                      'expert_verified': False, 'unknown_label': 255, 'negative_label': 0,
                                      'vessel_label': 1, 'patches': patches}), encoding='utf-8')
    return prepare(manifest, annotations, output / 'review'), manifest


def check(workspace, output, exercise=False):
    store = AnnotationStore(workspace)
    if store.manifest.get('task') != 'partial-vessels':
        raise ValueError('Expected vessel editor workspace.')
    if exercise and any(row['source_metadata']['author'] != 'Synthetic browser fixture' for row in store.rows.values()):
        raise ValueError('Automated editing is restricted to the generated synthetic fixture.')
    before = {str(p.relative_to(store.root)): digest(p) for p in store.annotations.rglob('*.json')}
    token = secrets.token_urlsafe(32)
    listener = socket.socket()
    listener.bind(('127.0.0.1', 0))
    base = f'http://127.0.0.1:{listener.getsockname()[1]}'
    server = uvicorn.Server(uvicorn.Config(create_app(store, token), log_level='warning', access_log=False))
    thread = threading.Thread(target=lambda: server.run(sockets=[listener]), daemon=True)
    thread.start()
    deadline = time.monotonic() + 10
    while not server.started:
        if not thread.is_alive() or time.monotonic() > deadline:
            raise RuntimeError('Editor did not start.')
        time.sleep(.05)
    errors, external, remote_responses = [], [], []
    output.mkdir(parents=True, exist_ok=False)
    try:
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(channel='msedge', headless=True)
            page = browser.new_page(viewport={'width': 1320, 'height': 1000})
            # Keep credentials out of navigation URLs and exception messages.
            page.add_init_script('sessionStorage.setItem("annotationToken", ' + json.dumps(token) + ');')
            page.on('pageerror', lambda error: errors.append(str(error).replace(token, '[redacted]')))
            page.on('response', lambda response: remote_responses.append(urlsplit(response.url).netloc)
                    if response.url.startswith(('http:', 'https:')) and not response.url.startswith(base + '/') else None)
            def boundary(route):
                if route.request.url.startswith(('http:', 'https:')) and not route.request.url.startswith(base + '/'):
                    external.append({'host': urlsplit(route.request.url).netloc, 'type': route.request.resource_type})
                    route.abort()
                else:
                    route.continue_()
            page.route('**/*', boundary)
            page.goto(base + '/')
            expect(page.locator('#saveDraft')).to_be_enabled(timeout=30000)
            expect(page.locator('#taskTitle')).to_contain_text('Сосуды')
            expect(page.locator('#statistics')).to_contain_text('неизвестно')
            expect(page.locator('#tool option').nth(2)).to_contain_text('неизвестно')
            expect(page.locator('#imageSelect option')).to_have_count(len(store.rows))
            expect(page.locator('#photo')).to_have_js_property('complete', True)
            page.locator('#zoom').select_option('4')
            if exercise:
                def click_native(x, y):
                    rect = page.locator('#mask').bounding_box()
                    page.mouse.click(rect['x'] + x / 128 * rect['width'], rect['y'] + y / 128 * rect['height'])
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
                exported = output / 'reviewed-synthetic.json'
                export_annotations(workspace, exported)
                restored = load_patches(workspace.parent.parent / 'manifest.json', exported)
                assert restored[0].labels[80, 80] == 255 and restored[0].labels[90, 90] == 0
            else:
                page.locator('#imageSelect').select_option('9')
                expect(page.locator('#position')).to_contain_text('10 / 12')
                page.locator('#zoom').select_option('2')
            page.screenshot(path=str(output / 'editor.png'))
            # The installed antivirus can inject this script into the browser.
            # It remains blocked by the test boundary; no antivirus settings are changed.
            unexpected = [row for row in external if row != {'host': 'me.kis.v2.scr.kaspersky-labs.com', 'type': 'script'}]
            if errors or unexpected or remote_responses:
                raise ValueError(json.dumps({'javascript_errors': errors, 'unexpected_external_attempts': unexpected,
                                             'remote_responses': remote_responses}))
            browser.close()
    finally:
        server.should_exit = True
        thread.join(timeout=10)
        listener.close()
        if thread.is_alive():
            raise RuntimeError('Editor test server did not exit.')
    after = {str(p.relative_to(store.root)): digest(p) for p in store.annotations.rglob('*.json')}
    if not exercise and before != after:
        raise ValueError('Read-only real annotation inspection changed a revision.')
    result = {'task': 'partial-vessels', 'patches': len(store.rows), 'synthetic_edits_exercised': exercise,
              'real_annotations_read_only': not exercise, 'javascript_errors': errors,
              'blocked_external_attempts': external, 'remote_responses': remote_responses,
              'expert_review_performed': False}
    (output / 'verification.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps(result))
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workspace', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    fixture, _ = synthetic_workspace(args.output / 'synthetic')
    check(fixture, args.output / 'synthetic-check', exercise=True)
    check(args.workspace, args.output / 'real-read-only')
