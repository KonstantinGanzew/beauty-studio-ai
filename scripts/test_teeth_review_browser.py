"""Check the local mask-review HTML, filters, images and offline behavior in Edge."""
import argparse
from pathlib import Path

from playwright.sync_api import expect, sync_playwright


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('--samples', type=int, required=True)
    args = parser.parse_args()
    errors, network = [], []
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(channel='msedge', headless=True)
        page = browser.new_page(viewport={'width': 1200, 'height': 1000})
        page.on('pageerror', lambda error: errors.append(str(error)))
        page.on('request', lambda request: network.append(request.url) if request.url.startswith('http') else None)
        page.goto((args.directory / 'index.html').resolve().as_uri())
        expect(page.locator('article')).to_have_count(args.samples)
        page.wait_for_function("Array.from(document.querySelectorAll('article:first-of-type img')).every(i=>i.complete&&i.naturalWidth>0)")
        page.locator('[data-filter="negative"]').click()
        expect(page.locator('article:visible')).to_have_count(args.samples // 2)
        page.locator('[data-filter="positive"]').click()
        expect(page.locator('article:visible')).to_have_count(args.samples // 2)
        page.locator('[data-filter="all"]').click()
        expect(page.locator('article:visible')).to_have_count(args.samples)
        page.screenshot(path=str(args.directory / 'review-screen.png'))
        assert not errors and not network, (errors, network)
        browser.close()
    print(f'PASS: {args.samples} cases, both filters, loaded images; no JS errors or HTTP requests.')


if __name__ == '__main__':
    main()
