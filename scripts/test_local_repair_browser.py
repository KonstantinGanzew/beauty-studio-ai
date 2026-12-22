"""Check every local restoration comparison and image using Edge."""
import json
from urllib.parse import unquote, urlparse

from playwright.sync_api import sync_playwright

from beautystudio.model_store import ROOT, digest
from scripts.review_local_repair import DIRECTORY


def check():
    gallery_path = DIRECTORY / "report.json"
    gallery = json.loads(gallery_path.read_text(encoding="utf-8"))
    output = ROOT / ".artifacts/native-repair-browser-v1"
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
        for index, item in enumerate([{"path": "index.html", "images": gallery["index_images"]}] + gallery["pages"]):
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
            if index == 0:
                page.screenshot(path=str(output / "index.png"))
            if index in (1, 2):
                for radius in (3, 12):
                    heading = page.get_by_role("heading", name=f"Радиус {radius} px · участок 64×64, показан с увеличением ×4", exact=True)
                    heading.evaluate("node => node.scrollIntoView({block:'start'})")
                    page.screenshot(path=str(output / f"patch-{index}-radius-{radius}.png"))
        browser.close()
    assert len(pages) == 65 and sum(row["images_loaded"] for row in pages) == 1472
    assert not errors and not remote
    result = {"gallery_report_sha256": digest(gallery_path), "pages": pages, "pages_loaded": 65, "images_loaded": 1472,
              "javascript_errors": errors, "external_requests": remote, "professional_quality_verified": False,
              "code_sha256": digest(ROOT / "scripts/test_local_repair_browser.py")}
    (output / "report.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    with (ROOT / "docs/results/native-repair-browser-v1.json").open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2)
    print(json.dumps({"pages": 65, "images": 1472}))


if __name__ == "__main__":
    check()
