"""Verify facial-skin review filters, rendered images and offline operation."""
import argparse
import json
from pathlib import Path

from playwright.sync_api import expect, sync_playwright


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    args = parser.parse_args()
    report = json.loads((args.directory / 'report.json').read_text())
    worse = sum(row['methods']['full_frame']['iou'] < row['methods']['mediapipe']['iou']
                for row in report['per_image'])
    errors, network = [], []
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(channel='msedge', headless=True)
        page = browser.new_page(viewport={'width': 1400, 'height': 1000})
        page.on('pageerror', lambda error: errors.append(str(error)))
        page.on('request', lambda request: network.append(request.url) if request.url.startswith('http') else None)
        page.goto((args.directory / 'index.html').resolve().as_uri())
        expect(page.locator('article')).to_have_count(report['samples'])
        page.wait_for_function("Array.from(document.querySelectorAll('article:first-of-type img')).every(i=>i.complete&&i.naturalWidth>0)")
        page.locator('[data-filter="worse"]').click()
        expect(page.locator('article:visible')).to_have_count(worse)
        page.locator('[data-filter="all"]').click()
        expect(page.locator('article:visible')).to_have_count(report['samples'])
        page.screenshot(path=str(args.directory / 'review-screen.png'))
        assert not errors and not network, (errors, network)
        browser.close()
    print(json.dumps({'samples': report['samples'], 'worse_filter_count': worse,
                      'images_loaded': True, 'javascript_errors': errors, 'http_requests': network}))


if __name__ == '__main__':
    main()
