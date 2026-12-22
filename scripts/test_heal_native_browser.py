"""Read every native comparison and local asset in Edge; never a quality approval."""
import json
from urllib.parse import unquote, urlparse

from playwright.sync_api import sync_playwright

from beautystudio.model_store import ROOT, digest
from scripts.review_heal_native import DIRECTORY


def check():
    gallery_path = DIRECTORY / "report.json"
    gallery = json.loads(gallery_path.read_text(encoding="utf-8"))
    output = ROOT / ".artifacts/heal-native-browser-v1"
    output.mkdir(exist_ok=False)
    pages, errors, remote = [], [], []
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(channel="msedge", headless=True)
        page = browser.new_page(viewport={"width": 1300, "height": 1100})
        page.on("pageerror", lambda error: errors.append(str(error)))
        def intercept(route):
            parsed = urlparse(route.request.url)
            if parsed.scheme in ("http", "https"):
                remote.append(parsed.netloc)
                route.abort()
            else:
                route.continue_()
        page.route("**/*", intercept)
        for item in [{"path": "index.html", "images": gallery["index_images"]}] + gallery["pages"]:
            path = DIRECTORY / item["path"]
            page.goto(path.as_uri(), wait_until="load")
            images = page.locator("img").evaluate_all("nodes => nodes.map(n => n.complete && n.naturalWidth > 0)")
            assert len(images) == item["images"] and all(images)
            links = page.locator("a").evaluate_all("nodes => nodes.map(n => n.getAttribute('href'))")
            for link in links:
                parsed = urlparse(link)
                assert not parsed.scheme and not parsed.netloc
                target = (path.parent / unquote(parsed.path)).resolve()
                assert target.is_relative_to(DIRECTORY) and target.is_file()
            pages.append({"path": item["path"], "images_loaded": len(images), "local_links": len(links)})
            if item["path"] == "index.html":
                page.screenshot(path=str(output / "index.png"))
            if item["path"].split('/')[0] in ("scin-0008-native", "scin-0018-native", "scin-0022-native"):
                identifier = item["path"].split('/')[0]
                page.screenshot(path=str(output / (identifier + "-source.png")))
                page.get_by_role("heading", name="Шесть выходов · Маска лица и тела", exact=True).scroll_into_view_if_needed()
                page.screenshot(path=str(output / (identifier + "-soft.png")))
        browser.close()
    assert len(pages) == 21 and sum(row["images_loaded"] for row in pages) == 620
    assert not errors and not remote
    result = {"gallery_report_sha256": digest(gallery_path), "pages": pages, "pages_loaded": 21, "images_loaded": 620,
              "javascript_errors": errors, "external_requests": remote, "professional_quality_verified": False,
              "code_sha256": digest(ROOT / "scripts/test_heal_native_browser.py")}
    (output / "report.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    destination = ROOT / "docs/results/heal-native-browser-v1.json"
    with destination.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2)
    print(json.dumps({"pages": 21, "images": 620, "summary_sha256": digest(destination)}))


if __name__ == "__main__":
    check()
