"""Exercise the experimental White Teeth UI against the actual local service and models."""
import argparse
import json

import numpy as np
from playwright.sync_api import expect, sync_playwright

from beautystudio.imaging import load_rgb, png_bit_depth, save_rgb
from beautystudio.model_store import ROOT
from beautystudio.server import data_home
from scripts.make_rgb16_fixture import make_fixture


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bit-depth', type=int, choices=[8, 16], default=8)
    args = parser.parse_args()
    source_path = ROOT / '.artifacts/skin-smoke-2/input.png'
    source, profile = load_rgb(source_path)
    if args.bit_depth == 16:
        source = make_fixture(source)
        source_path = ROOT / '.artifacts/teeth-browser-source16.png'
        save_rgb(source_path, source, profile)
    connection = json.loads((data_home() / 'connection.json').read_text())
    errors, requests, jobs = [], [], []
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(channel='msedge', headless=True)
        page = browser.new_page(viewport={'width': 430, 'height': 1200})
        page.on('pageerror', lambda error: errors.append(str(error)))
        page.on('request', lambda request: requests.append(request.post_data_json)
                if request.url.endswith('/run') else None)
        page.on('response', lambda response: jobs.append(response.json()['id'])
                if response.request.method == 'POST' and response.url.endswith('/v1/jobs') else None)
        url = f"http://127.0.0.1:{connection['port']}/#{connection['token']}"
        page.goto(url)
        tooth = page.locator('[data-module="white_teeth"]')
        expect(tooth).to_be_enabled(timeout=30000)
        page.locator('#refineSkin').check()
        page.locator('#protectFeatures').uncheck()
        tooth.click()
        expect(page.locator('#refineSkinRow')).to_be_hidden()
        expect(page.locator('#skinSettings')).to_be_hidden()
        expect(page.locator('#protectFeatures')).to_be_checked()
        expect(page.locator('#protectFeatures')).to_be_disabled()
        expect(page.locator('#feather')).to_have_value('1')
        page.locator('#inputFile').set_input_files(source_path)
        page.locator('#preview').click()
        expect(page.locator('#apply')).to_be_enabled(timeout=120000)
        assert requests[-1]['module'] == 'white_teeth'
        assert requests[-1]['protect_features'] and not requests[-1]['refine_skin']
        expect(page.locator('#warnings')).to_contain_text('экспериментальный')
        page.locator('#showMask').click()
        page.screenshot(path=str(ROOT / f'.artifacts/teeth-panel-mask{args.bit_depth}.png'), full_page=True)
        page.locator('#showMask').click()
        with page.expect_download() as downloaded:
            page.locator('#apply').click()
        output = ROOT / f'.artifacts/teeth-browser-result{args.bit_depth}.png'
        downloaded.value.save_as(output)
        result, _ = load_rgb(output)
        assert png_bit_depth(output) == args.bit_depth and np.any(result != source)
        page.locator('#teethThreshold').select_option('0.95')
        expect(page.locator('#apply')).to_be_disabled()
        page.locator('[data-module="skin_mask"]').click()
        expect(page.locator('#protectFeatures')).not_to_be_checked()
        expect(page.locator('#feather')).to_have_value('2')
        expect(page.locator('#refineSkin')).to_be_checked()
        # A machine without the optional model must not advertise an executable tool.
        def absent_model(route):
            response = route.fetch()
            health = response.json()
            health['capabilities']['white_teeth'] = False
            route.fulfill(response=response, json=health)
        page.route('**/v1/health', absent_model)
        page.goto('about:blank')
        page.goto(url)
        expect(page.locator('#preview')).to_be_enabled(timeout=30000)
        expect(tooth).to_be_disabled()
        assert not errors, errors
        browser.close()
    report = {'bit_depth': args.bit_depth, 'jobs': jobs, 'real_inference': True,
              'download_preserves_depth': True, 'missing_model_disabled': True, 'javascript_errors': errors}
    (ROOT / f'.artifacts/teeth-browser-{args.bit_depth}.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report))


if __name__ == '__main__':
    main()
