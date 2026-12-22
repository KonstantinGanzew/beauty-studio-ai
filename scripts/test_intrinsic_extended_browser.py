"""Visit every extended-study comparison locally and reject escaped or remote links."""
import json
from urllib.parse import unquote, urlparse

from playwright.sync_api import sync_playwright

from beautystudio.model_store import ROOT, digest


def check():
    directory = ROOT/'.artifacts/intrinsic-extended-review-v1'
    report_path = directory/'report.json'
    report = json.loads(report_path.read_text(encoding='utf-8'))
    output = ROOT/'.artifacts/intrinsic-extended-browser-v1'
    output.mkdir(exist_ok=False)
    pages, errors, external = [], [], []
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(channel='msedge', headless=True)
        page = browser.new_page(viewport={'width': 1600, 'height': 1100})
        page.on('pageerror', lambda error: errors.append(str(error)))

        def intercept(route):
            if urlparse(route.request.url).scheme in ('http', 'https'):
                external.append(urlparse(route.request.url).netloc)
                route.abort()
            else:
                route.continue_()

        page.route('**/*', intercept)
        for index, item in enumerate([{'path': 'index.html', 'images': 32}]+report['pages']):
            path = directory/item['path']
            page.goto(path.as_uri(), wait_until='load')
            page.locator('details').evaluate_all('(nodes) => nodes.forEach(node => node.open = true)')
            loaded = page.locator('img').evaluate_all('(nodes) => nodes.map(node => node.complete && node.naturalWidth > 0)')
            assert len(loaded) == item['images'] and all(loaded)
            links = page.locator('a').evaluate_all('(nodes) => nodes.map(node => node.getAttribute("href"))')
            for link in links:
                parsed = urlparse(link)
                assert not parsed.scheme and not parsed.netloc
                target = (path.parent/unquote(parsed.path)).resolve()
                assert target.is_relative_to(directory) and target.is_file()
            pages.append({'path': item['path'], 'images_loaded': len(loaded), 'local_links': len(links)})
            if index < 2:
                page.screenshot(path=str(output/('index.png' if index == 0 else 'first-subject.png')))
        browser.close()
    assert len(pages) == 33 and sum(item['images_loaded'] for item in pages) == 1056
    assert not errors and not external
    result = {'gallery_report_sha256': digest(report_path), 'pages': pages,
              'pages_loaded': len(pages), 'images_loaded': 1056, 'javascript_errors': errors,
              'external_requests': external, 'professional_quality_verified': False,
              'code_sha256': digest(ROOT/'scripts/test_intrinsic_extended_browser.py')}
    (output/'report.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    destination = ROOT/'docs/results/intrinsic-extended-browser-v1.json'
    with destination.open('x', encoding='utf-8') as stream:
        json.dump(result, stream, indent=2)
    print(json.dumps({'pages': len(pages), 'images': 1056, 'summary_sha256': digest(destination)}), flush=True)


if __name__ == '__main__':
    check()
