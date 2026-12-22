"""Optional Edge/Playwright check of offline paired-retouching reports."""
import argparse
import json
from pathlib import Path

from playwright.sync_api import expect, sync_playwright

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("report", type=Path)
parser.add_argument("--screenshot", type=Path)
args = parser.parse_args()
report = json.loads((args.report.parent / "report.json").read_text(encoding="utf-8"))
cases = [row for row in report["per_image"] if "assets" in row]
if not cases:
    raise ValueError("The UI test needs visualized samples.")
errors, remote = [], []
with sync_playwright() as playwright:
    browser = playwright.chromium.launch(channel="msedge", headless=True)
    page = browser.new_page(viewport={"width": 1100, "height": 1100}, device_scale_factor=1)
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.on("request", lambda request: remote.append(request.url)
            if request.url.startswith(("http://", "https://")) else None)
    page.goto(args.report.resolve().as_uri())
    expect(page.locator(".case")).to_have_count(len(cases))
    section = page.locator(".case").first
    width = int(section.get_attribute("data-width"))
    expect(section.locator(".base")).to_have_js_property("naturalWidth", width)
    expect(section.locator(".comparison")).to_have_js_property("naturalWidth", width)
    for mode in ("target", "result"):
        section.locator(".right").select_option(mode)
        expect(section.locator(".comparison")).to_have_attribute("src", f"{cases[0]['assets']}/{mode}.png")
        expect(section.locator(".comparison")).to_have_js_property("complete", True)
        expect(section.locator(".comparison")).to_have_js_property("naturalWidth", width)
    section.locator(".split").fill("20")
    expect(section.locator(".comparison")).to_have_css("clip-path", "inset(0px 0px 0px 20%)")
    for mask in ("protected", "editable"):
        section.locator(".mask").select_option(mask)
        expect(section.locator(".overlay")).to_be_visible()
        expect(section.locator(".overlay")).to_have_js_property("naturalWidth", width)
    section.locator(".mask").select_option("none")
    expect(section.locator(".overlay")).to_be_hidden()
    section.locator(".zoom").select_option("4")
    expect(section.locator(".stage")).to_have_css("width", f"{width * 4}px")
    if args.screenshot:
        args.screenshot.parent.mkdir(parents=True, exist_ok=True)
        page.screenshot(path=str(args.screenshot), full_page=True)
    assert not errors, errors
    assert not remote, remote
    browser.close()
print("PASS: paired source/result/reference slider, masks, zoom; no JS errors or network requests.")
