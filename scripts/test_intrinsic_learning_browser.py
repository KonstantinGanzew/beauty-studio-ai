"""Open every validation subject page and check all local comparisons in Edge."""
import json
from urllib.parse import unquote, urlparse

from playwright.sync_api import sync_playwright

from beautystudio.model_store import ROOT, digest


def check():
    directory = ROOT/'.artifacts/intrinsic-learning-review-v1'
    report = json.loads((directory/'report.json').read_text(encoding='utf-8'))
    output = ROOT/'.artifacts/intrinsic-learning-browser-v1'
    output.mkdir(exist_ok=False)
    errors, external, pages = [], [], []
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(channel='msedge', headless=True)
        page = browser.new_page(viewport={'width': 1600, 'height': 1100})
        page.on('pageerror', lambda error: errors.append(str(error)))

        def intercept(route):
            if route.request.url.startswith(('http:', 'https:')):
                external.append(urlparse(route.request.url).netloc)
                route.abort()
            else:
                route.continue_()

        page.route('**/*', intercept)
        items = [{'path': 'index.html', 'images': report['index_images']}, *report['pages']]
        for index, item in enumerate(items):
            path = directory/item['path']
            assert path.resolve().is_relative_to(directory.resolve())
            page.goto(path.as_uri(), wait_until='load')
            page.locator('details').evaluate_all('(nodes) => nodes.forEach(node => node.open = true)')
            page.wait_for_function('Array.from(document.images).every(image => image.complete && image.naturalWidth > 0)')
            images = page.locator('img').count()
            assert images == item['images']
            links = page.locator('a').evaluate_all('(nodes) => nodes.map(node => node.getAttribute("href"))')
            for link in links:
                parsed = urlparse(link)
                target = (path.parent/unquote(parsed.path)).resolve()
                assert not parsed.scheme and target.is_relative_to(directory.resolve()) and target.is_file()
            if index < 2:
                page.screenshot(path=str(output/('index.png' if index == 0 else 'first-subject.png')))
            assert not errors and not external
            pages.append({'path': item['path'], 'images_loaded': images, 'local_links': len(links)})
        browser.close()
    result = {'gallery_report_sha256': digest(directory/'report.json'), 'pages': pages,
              'pages_loaded': len(pages), 'images_loaded': sum(item['images_loaded'] for item in pages),
              'javascript_errors': errors, 'external_requests': external}
    (output/'report.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps({'pages_loaded': result['pages_loaded'], 'images_loaded': result['images_loaded'],
                      'javascript_errors': errors, 'external_requests': external}))


if __name__ == '__main__':
    check()
