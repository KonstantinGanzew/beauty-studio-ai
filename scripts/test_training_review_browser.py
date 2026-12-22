"""Optional offline report UI check; requires Playwright and Microsoft Edge."""
import argparse
import json
from pathlib import Path

from playwright.sync_api import expect, sync_playwright

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("report", type=Path)
parser.add_argument("--screenshot", type=Path)
args = parser.parse_args()
report = json.loads((args.report.parent / "review.json").read_text(encoding="utf-8"))
if report["visualized_images"] < 1:
    raise ValueError("The UI test needs at least one visualized image.")
errors, remote_requests = [], []
with sync_playwright() as playwright:
    browser = playwright.chromium.launch(channel="msedge", headless=True)
    page = browser.new_page(viewport={"width": 1100, "height": 950}, device_scale_factor=1)
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.on("request", lambda request: remote_requests.append(request.url)
            if request.url.startswith(("http://", "https://")) else None)
    page.goto(args.report.resolve().as_uri())
    expect(page.locator(".case")).to_have_count(report["visualized_images"])
    section = page.locator(".case").first
    expect(section.locator(".base")).to_be_visible()
    for index, row in enumerate(row for row in report["per_image"] if "assets" in row):
        case = page.locator(".case").nth(index)
        for selector in (".base", ".overlay"):
            expect(case.locator(selector)).to_have_js_property("complete", True)
            expect(case.locator(selector)).to_have_js_property("naturalWidth", row["width"])
    for mode in ("prediction", "labels", "original", "errors"):
        section.locator("select").select_option(mode)
        if mode == "original":
            expect(section.locator(".overlay")).to_be_hidden()
        else:
            expect(section.locator(".overlay")).to_be_visible()
            expect(section.locator(".overlay")).to_have_attribute("src", f"case-00000/{mode}.png")
            expect(section.locator(".overlay")).to_have_js_property("complete", True)
            expect(section.locator(".overlay")).to_have_js_property("naturalWidth", report["per_image"][0]["width"])
    section.locator(".native").check()
    expect(section.locator(".viewport")).to_have_class("viewport at-native")
    section.locator(".native").uncheck()
    if args.screenshot:
        args.screenshot.parent.mkdir(parents=True, exist_ok=True)
        page.screenshot(path=str(args.screenshot), full_page=True)
    assert not errors, errors
    assert not remote_requests, remote_requests
    browser.close()
print("PASS: offline report, image loading, overlay modes, native zoom; no JS errors or network requests.")
