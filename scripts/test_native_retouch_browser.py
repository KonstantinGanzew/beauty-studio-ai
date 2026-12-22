"""Verify native retouch HTML reviews using local files in Edge."""
import argparse
import json
from pathlib import Path
from urllib.parse import unquote, urlparse

from playwright.sync_api import sync_playwright


def verify(directories, output):
    output.mkdir(parents=True, exist_ok=False)
    records = []
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(channel='msedge', headless=True)
        for directory in directories:
            page = browser.new_page(viewport={'width': 1440, 'height': 1000})
            errors, external = [], []
            page.on('pageerror', lambda error: errors.append(str(error)))

            def intercept(route):
                if route.request.url.startswith(('http:', 'https:')):
                    external.append(urlparse(route.request.url).netloc)
                    route.abort()
                else:
                    route.continue_()

            page.route('**/*', intercept)
            page.goto((directory / 'index.html').resolve().as_uri(), wait_until='load')
            images = page.locator('img').evaluate_all('(imgs) => imgs.map(i => i.complete && i.naturalWidth>0)')
            links = page.locator('a').evaluate_all('(links) => links.map(a => a.getAttribute("href"))')
            if not (images and all(images) and not errors and not external):
                raise ValueError('HTML review contains unloaded images, script errors or external requests.')
            if not all(not urlparse(link).scheme and (directory / unquote(link)).is_file() for link in links):
                raise ValueError('HTML review has a missing or external link.')
            page.screenshot(path=str(output / (directory.name+'.png')))
            records.append({'report': directory.name, 'images_loaded': len(images), 'local_links': len(links),
                            'javascript_errors': errors, 'external_requests': external})
            page.close()
        browser.close()
    (output / 'verification.json').write_text(json.dumps(records, indent=2), encoding='utf-8')
    print(json.dumps(records))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--review', type=Path, action='append', required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    verify(args.review, args.output)
