"""Check every local decomposition preview and link in headless Edge."""
import argparse
import json
from pathlib import Path
from urllib.parse import urlparse

from playwright.sync_api import sync_playwright

from beautystudio.model_store import ROOT


def check(directory=None, output=None, expected_images=30, expected_links=None):
    directory = (directory or ROOT / '.artifacts/marigold-controls-v1').resolve()
    output = (output or ROOT / '.artifacts/marigold-browser-v1').resolve()
    expected_links = expected_images if expected_links is None else expected_links
    output.mkdir(exist_ok=False)
    errors, external = [], []
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(channel='msedge', headless=True)
        page = browser.new_page(viewport={'width': 1440, 'height': 1000})
        page.on('pageerror', lambda error: errors.append(str(error)))

        def intercept(route):
            if route.request.url.startswith(('http:', 'https:')):
                external.append(urlparse(route.request.url).netloc)
                route.abort()
            else:
                route.continue_()

        page.route('**/*', intercept)
        page.goto((directory / 'index.html').as_uri(), wait_until='load')
        images = page.locator('img').evaluate_all('(imgs) => imgs.map(i => i.complete && i.naturalWidth>0)')
        links = page.locator('a').evaluate_all('(links) => links.map(a => a.getAttribute("href"))')
        assert len(images) == expected_images and all(images) and not errors and not external
        assert len(links) == expected_links and all(not urlparse(link).scheme and (directory / link).is_file() for link in links)
        page.screenshot(path=str(output / 'review.png'))
        browser.close()
    result = {'images_loaded': len(images), 'local_links': len(links),
              'javascript_errors': errors, 'external_requests': external}
    (output / 'verification.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps(result))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--directory', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--expected-images', type=int, default=30)
    parser.add_argument('--expected-links', type=int)
    args = parser.parse_args()
    check(args.directory, args.output, args.expected_images, args.expected_links)
