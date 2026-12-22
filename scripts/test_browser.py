"""Optional UI integration check; requires pip install playwright==1.53.0 and Edge."""
import argparse
import json
from playwright.sync_api import expect, sync_playwright

from beautystudio.model_store import ROOT
from beautystudio.server import data_home
from beautystudio.imaging import load_rgb, png_bit_depth, save_rgb
from scripts.make_rgb16_fixture import make_fixture

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--bit-depth", type=int, choices=[8, 16], default=8)
parser.add_argument("--refine", action="store_true")
parser.add_argument("--detail-skin", action="store_true")
args = parser.parse_args()


def fixture(name):
    source = ROOT / ".artifacts" / name / "input.png"
    if args.bit_depth == 8:
        return source
    image, profile = load_rgb(source)
    path = ROOT / ".artifacts" / f"browser-{name}-rgb16.png"
    save_rgb(path, make_fixture(image), profile)
    return path

connection = json.loads((data_home() / "connection.json").read_text())
errors = []
with sync_playwright() as playwright:
    browser = playwright.chromium.launch(channel="msedge", headless=True)
    page = browser.new_page(viewport={"width": 430, "height": 1100}, device_scale_factor=1)
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.goto(f"http://127.0.0.1:{connection['port']}/#{connection['token']}")
    expect(page.locator("#preview")).to_be_enabled(timeout=30000)
    assert page.locator(".planned:disabled").count() == 7
    expect(page.locator("#refineSkin")).not_to_be_checked()
    expect(page.locator("#detailSkin")).not_to_be_checked()
    if args.detail_skin:
        page.locator("#detailSkin").check()
        page.locator("#region").select_option('body')
        expect(page.locator("#detailSkin")).to_be_disabled()
        page.locator("#region").select_option('both')
        expect(page.locator("#detailSkin")).to_be_enabled()
    if args.refine:
        page.locator("#refineSkin").check()
    page.locator("#inputFile").set_input_files(fixture("skin-smoke-2"))
    page.locator("#preview").click()
    expect(page.locator("#apply")).to_be_enabled(timeout=90000)
    assert page.locator("#previewCanvas").is_visible()
    expect(page.locator("#previewInfo")).to_contain_text("Лиц с защитой: 1")
    if args.detail_skin:
        expect(page.locator("#previewInfo")).to_contain_text("EasyPortrait")
        expect(page.locator("#warnings")).to_contain_text("Детальная маска лица")
    if args.refine:
        expect(page.locator("#warnings")).to_contain_text("уточнение SAM2")
    page.locator("#showProtection").click()
    expect(page.locator("#showProtection")).to_have_text("Сравнение")
    expect(page.locator("#compareControls")).to_be_hidden()
    page.screenshot(path=str(ROOT / ".artifacts" / "panel-protection.png"), full_page=True)
    page.locator("#showMask").click()
    expect(page.locator("#showProtection")).to_have_text("Защита")
    page.locator("#showMask").click()
    expect(page.locator("#compareControls")).to_be_visible()
    page.locator("#split").fill("20")
    page.screenshot(path=str(ROOT / ".artifacts" / "panel-skin.png"), full_page=True)
    with page.expect_download() as downloaded:
        page.locator("#apply").click()
    downloaded.value.save_as(ROOT / ".artifacts" / "browser-mask.png")
    page.locator("#protectFeatures").uncheck()
    expect(page.locator("#featureMargin")).to_be_disabled()
    expect(page.locator("#apply")).to_be_disabled()
    page.locator("#preview").click()
    expect(page.locator("#apply")).to_be_enabled(timeout=90000)
    expect(page.locator("#warnings")).to_contain_text("защита глаз, губ и бровей отключена")
    page.locator("#protectFeatures").check()
    expect(page.locator("#featureMargin")).to_be_enabled()
    page.locator('[data-module="heal"]').click()
    assert page.locator("#apply").is_disabled()
    page.locator("#inputFile").set_input_files(fixture("heal-smoke"))
    page.locator("#maskFile").set_input_files(ROOT / ".artifacts" / "heal-smoke" / "selection.png")
    page.locator("#preview").click()
    expect(page.locator("#apply")).to_be_enabled(timeout=120000)
    page.screenshot(path=str(ROOT / ".artifacts" / "panel-heal.png"), full_page=True)
    with page.expect_download() as downloaded:
        page.locator("#apply").click()
    result_path = ROOT / ".artifacts" / f"browser-heal-rgb{args.bit_depth}.png"
    downloaded.value.save_as(result_path)
    assert png_bit_depth(result_path) == args.bit_depth
    if args.refine:
        expect(page.locator("#warnings")).to_contain_text("уточнение SAM2")
        page.locator("#skinOnly").uncheck()
        expect(page.locator("#refineSkin")).to_be_disabled()
        expect(page.locator("#apply")).to_be_disabled()
        page.locator("#skinOnly").check()
        expect(page.locator("#refineSkin")).to_be_enabled()
    if args.detail_skin:
        page.locator("#skinOnly").uncheck()
        expect(page.locator("#detailSkin")).to_be_disabled()
        page.locator("#skinOnly").check()
        expect(page.locator("#detailSkin")).to_be_enabled()
        expect(page.locator("#warnings")).to_contain_text("Детальная маска лица")
    page.locator("#strength").fill("30")
    assert page.locator("#apply").is_disabled()
    assert not errors, errors
    browser.close()
print(f"PASS: real Skin Mask + Heal RGB{args.bit_depth}, detail_skin={args.detail_skin}, SAM2={args.refine}; face protection, compare, mask, download, invalidation; no JS errors. Seven planned modules remain disabled.")
if args.detail_skin:
    (ROOT / '.artifacts' / f'face-skin-browser-{args.bit_depth}.json').write_text(json.dumps({
        'bit_depth': args.bit_depth, 'detail_skin': True, 'refine_skin': args.refine,
        'skin_mask_and_heal_real_inference': True, 'unsupported_settings_disabled': True,
        'result_depth_verified': True, 'javascript_errors': errors}, indent=2))
