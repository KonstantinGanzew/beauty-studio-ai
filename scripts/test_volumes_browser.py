"""Exercise the real local Portrait Volumes UI/service in Edge (no Photoshop mock)."""
import argparse
import json
from pathlib import Path
from urllib.parse import urlparse

import numpy as np
from PIL import Image, ImageCms
from playwright.sync_api import expect, sync_playwright

from beautystudio.imaging import load_rgb
from beautystudio.server import data_home


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    connection = json.loads((data_home() / 'connection.json').read_text())
    url = f"http://127.0.0.1:{connection['port']}/"
    errors, runs, external = [], [], []
    mode = {'missing': False}
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(channel='msedge', headless=True)
        page = browser.new_page(viewport={'width': 470, 'height': 1200})
        page.on('pageerror', lambda error: errors.append(str(error).replace(connection['token'], '[redacted]')))

        def intercept(route):
            parsed = urlparse(route.request.url)
            if parsed.hostname not in ('127.0.0.1', 'localhost'):
                external.append(parsed.hostname)
                route.abort()  # Browser request only; never change OS protection.
            elif mode['missing'] and parsed.path == '/v1/health':
                response = route.fetch()
                payload = response.json()
                payload['capabilities']['portrait_volumes'] = False
                route.fulfill(response=response, json=payload)
            else:
                route.continue_()

        def requested(request):
            path = urlparse(request.url).path
            if request.method == 'POST' and path.endswith('/run'):
                runs.append({'id': path.split('/')[3], 'options': request.post_data_json})

        def connect():
            page.goto(url)  # Keep the secret out of navigation error diagnostics.
            page.evaluate('(token) => { window.location.hash = token; }', connection['token'])
            page.locator('#connect').click()
            expect(page.locator('#preview')).to_be_enabled(timeout=30000)
            assert page.url == url

        page.route('**/*', intercept)
        page.on('request', requested)
        connect()
        volumes = page.locator('[data-module="portrait_volumes"]')
        expect(volumes).to_be_enabled()
        page.locator('#protectFeatures').uncheck()
        page.locator('#detailSkin').check()
        page.locator('#refineSkin').check()
        page.locator('#region').select_option('body')
        volumes.click()
        expect(page.locator('#protectFeatures')).to_be_checked()
        expect(page.locator('#protectFeatures')).to_be_disabled()
        for control in ('regionRow', 'detailSkinRow', 'refineSkinRow'):
            expect(page.locator('#' + control)).to_be_hidden()
        expect(page.locator('#threshold')).to_be_visible()
        page.locator('#strength').fill('50')
        page.locator('#inputFile').set_input_files(args.input)
        page.locator('#preview').click()
        expect(page.locator('#apply')).to_be_enabled(timeout=120000)
        run = runs[-1]
        options = run['options']
        assert options['module'] == 'portrait_volumes' and options['region'] == 'face'
        assert options['strength'] == .5 and options['skin_only'] and options['protect_features']
        assert not options['refine_skin'] and not options['detail_skin'] and not options['photoshop_composite']
        directory = data_home() / 'jobs' / run['id']
        report = json.loads((directory / 'report.json').read_text(encoding='utf-8'))
        assert report['volume_analysis']['accepted_faces'] > 0
        assert not report['volume_analysis']['professional_quality_evaluated']
        assert report['outside_mask_max_error'] == report['protected_max_error'] == 0
        with page.expect_download() as downloaded:
            page.locator('#apply').click()
        downloaded.value.save_as(args.output / 'downloaded-result.png')
        actual, _ = load_rgb(args.output / 'downloaded-result.png')
        expected, _ = load_rgb(directory / 'result.png')
        assert np.array_equal(actual, expected)
        for control in ('showMask', 'showProtection'):
            page.locator('#' + control).click()
            page.locator('#' + control).click()
        page.screenshot(path=str(args.output / 'browser-volumes.png'), full_page=True)
        page.locator('#strength').fill('30')
        expect(page.locator('#apply')).to_be_disabled()
        page.locator('[data-module="skin_mask"]').click()
        expect(page.locator('#protectFeatures')).not_to_be_checked()
        expect(page.locator('#region')).to_have_value('body')
        expect(page.locator('#detailSkin')).to_be_checked()
        expect(page.locator('#refineSkin')).to_be_checked()
        # A failed detection must not become a successful unchanged result.
        blank = args.output / 'blank.png'
        Image.new('RGB', (512, 512), (128, 128, 128)).save(
            blank, icc_profile=ImageCms.ImageCmsProfile(ImageCms.createProfile('sRGB')).tobytes())
        volumes.click()
        page.locator('#inputFile').set_input_files(blank)
        page.locator('#preview').click()
        expect(page.locator('#message')).to_contain_text('Коррекция не создана', timeout=120000)
        expect(page.locator('#apply')).to_be_disabled()
        mode['missing'] = True
        page.goto('about:blank')
        connect()
        expect(volumes).to_be_disabled()
        assert not errors, errors
        browser.close()
    verification = {'real_local_inference': True, 'download_matches_result': True,
                    'forced_face_and_protection': True, 'other_module_settings_restored': True,
                    'strength_invalidates_preview': True, 'no_face_rejected': True,
                    'missing_capability_disabled': True, 'javascript_errors': errors,
                    'blocked_external_hosts': sorted(set(external)), 'runs': runs}
    (args.output / 'verification.json').write_text(json.dumps(verification, indent=2), encoding='utf-8')
    print('PASS: real browser volume inference, download, controls, invalidation and no-face rejection.')


if __name__ == '__main__':
    main()
