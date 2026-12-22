"""Verify every local comparison page, image and link with Edge."""
import json
from urllib.parse import unquote, urlparse

from playwright.sync_api import sync_playwright

from beautystudio.model_store import ROOT, digest
from scripts.review_pixelmaster import DIRECTORY


def check():
    report_path = DIRECTORY / "report.json"
    gallery = json.loads(report_path.read_text(encoding="utf-8"))
    output = ROOT / ".artifacts/pixelmaster-browser-v1"
    output.mkdir(exist_ok=False)
    pages, errors, remote = [], [], []
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(channel="msedge", headless=True)
        page = browser.new_page(viewport={"width": 1600, "height": 1100})
        page.on("pageerror", lambda error: errors.append(str(error)))
        def intercept(route):
            parsed = urlparse(route.request.url)
            if parsed.scheme in ("http", "https"):
                remote.append(parsed.netloc)
                route.abort()
            else:
                route.continue_()
        page.route("**/*", intercept)
        for index, item in enumerate([{"path": "index.html", "images": gallery["index_images"]}] + gallery["pages"]):
            path = DIRECTORY / item["path"]
            page.goto(path.as_uri(), wait_until="load")
            page.locator("details").evaluate_all("nodes => nodes.forEach(node => node.open = true)")
            images = page.locator("img").evaluate_all("nodes => nodes.map(node => node.complete && node.naturalWidth > 0)")
            assert len(images) == item["images"] and all(images)
            links = page.locator("a").evaluate_all("nodes => nodes.map(node => node.getAttribute('href'))")
            for link in links:
                parsed = urlparse(link)
                assert not parsed.scheme and not parsed.netloc
                target = (path.parent / unquote(parsed.path)).resolve()
                assert target.is_relative_to(DIRECTORY) and target.is_file()
            pages.append({"path": item["path"], "images_loaded": len(images), "local_links": len(links)})
            if index < 2:
                page.screenshot(path=str(output / ("index.png" if index == 0 else "first-subject.png")))
                if index == 1:
                    page.get_by_role("heading", name="Без экспертного эталона").scroll_into_view_if_needed()
                    page.screenshot(path=str(output / "first-subject-unpaired.png"))
        browser.close()
    assert len(pages) == 33 and sum(item["images_loaded"] for item in pages) == 960
    assert not errors and not remote
    result = {"gallery_report_sha256": digest(report_path), "pages": pages, "pages_loaded": 33,
              "images_loaded": 960, "javascript_errors": errors, "external_requests": remote,
              "professional_quality_verified": False, "code_sha256": digest(ROOT / "scripts/test_pixelmaster_browser.py")}
    (output / "report.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    destination = ROOT / "docs/results/pixelmaster-browser-v1.json"
    with destination.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2)
    print(json.dumps({"pages": 33, "images": 960, "summary_sha256": digest(destination)}))


if __name__ == "__main__":
    check()
