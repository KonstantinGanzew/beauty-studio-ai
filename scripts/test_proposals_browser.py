"""Optional Edge integration: real proposal inference, plus an explicitly mocked CEP UI bridge."""
import argparse
import base64
import json
from pathlib import Path
from urllib.parse import urlparse

import numpy as np
from PIL import Image
from playwright.sync_api import expect, sync_playwright

from beautystudio.imaging import load_rgb
from beautystudio.model_store import ROOT
from beautystudio.server import data_home


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT / "data/local/scin-acne-annotation-v1/images/scin-0000.png")
    parser.add_argument("--output", type=Path, default=ROOT / ".artifacts/proposals-browser-v1")
    args = parser.parse_args()
    if not args.input.is_file():
        parser.error("Supply a local RGB PNG with visible candidate regions using --input.")
    args.output.mkdir(parents=True, exist_ok=True)
    connection = json.loads((data_home() / "connection.json").read_text())
    url = f"http://127.0.0.1:{connection['port']}/#{connection['token']}"
    errors, runs, external = [], [], []
    bridge_mock = """
    window.BeautyBridge.cep = true;
    window.hostCalls = [];
    window.rejectSelection = false;
    window.BeautyBridge.host = async function(method, args) {
        window.hostCalls.push({method:method, args:args});
        if (method === 'exportSnapshot') {
            var bytes = Uint8Array.from(atob(SOURCE_BASE64), function(c) { return c.charCodeAt(0); });
            await window.BeautyBridge.request('PUT', '/v1/jobs/'+args.job+'/upload/input', new Blob([bytes]));
            return {snapshot:{docID:123, historyID:1, job:args.job}};
        }
        if (method === 'apply') { return {docID:123, layerID:456}; }
        if (method === 'layerAction' && args.action === 'selection' && window.rejectSelection) {
            throw new Error('Empty edited mask test');
        }
        return {ok:true};
    };
    """.replace("SOURCE_BASE64", json.dumps(base64.b64encode(args.input.read_bytes()).decode()))
    mode = {"mock": False, "missing_model": False}
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(channel="msedge", headless=True)
        page = browser.new_page(viewport={"width": 470, "height": 1200})
        page.on("pageerror", lambda error: errors.append(str(error)))

        def route_request(route):
            parsed = urlparse(route.request.url)
            if parsed.hostname not in ("127.0.0.1", "localhost"):
                # Some installations inject an antivirus script into local HTTP.
                # Block that browser request only; never modify OS protection.
                external.append(parsed.hostname)
                route.abort()
            elif mode["mock"] and parsed.path.endswith("/bridge.js"):
                response = route.fetch()
                route.fulfill(response=response, body=response.text() + bridge_mock)
            elif mode["missing_model"] and parsed.path == "/v1/health":
                response = route.fetch()
                payload = response.json()
                payload["capabilities"]["heal_proposals"] = False
                route.fulfill(response=response, json=payload)
            else:
                route.continue_()

        def requested(request):
            path = urlparse(request.url).path
            if request.method == "POST" and path.endswith("/run"):
                runs.append({"id": path.split("/")[3], "options": request.post_data_json})

        page.route("**/*", route_request)
        page.on("request", requested)
        page.goto(url)
        proposals = page.locator('[data-module="defect_mask"]')
        expect(proposals).to_be_enabled(timeout=30000)
        page.locator("#protectFeatures").uncheck()
        proposals.click()
        expect(page.locator("#protectFeatures")).to_be_checked()
        expect(page.locator("#protectFeatures")).to_be_disabled()
        expect(page.locator("#strengthSettings")).to_be_hidden()
        expect(page.locator("#proposalSettings")).to_be_visible()
        page.locator('[data-module="heal"]').click()
        expect(page.locator("#protectFeatures")).not_to_be_checked()
        proposals.click()
        page.locator("#inputFile").set_input_files(args.input)
        page.locator("#preview").click()
        expect(page.locator("#apply")).to_be_enabled(timeout=120000)
        expect(page.locator("#afterLabel")).to_contain_text("НЕ РЕТУШЬ")
        expect(page.locator("#warnings")).to_contain_text("не подтверждённые дефекты")
        run = runs[-1]
        assert run["options"]["strength"] == 1 and run["options"]["skin_only"]
        assert run["options"]["protect_features"] and run["options"]["proposal_threshold"] == .5
        directory = data_home() / "jobs" / run["id"]
        report = json.loads((directory / "report.json").read_text(encoding="utf-8"))
        assert report["image_unchanged"] and report["proposal_analysis"]["review_required"]
        source, _ = load_rgb(directory / "input.png")
        result, _ = load_rgb(directory / "result.png")
        assert np.array_equal(source, result)
        with page.expect_download() as downloaded:
            page.locator("#apply").click()
        downloaded.value.save_as(args.output / "downloaded-mask.png")
        assert np.array_equal(np.array(Image.open(args.output / "downloaded-mask.png")),
                              np.array(Image.open(directory / "mask.png")))
        page.screenshot(path=str(args.output / "browser-proposals.png"), full_page=True)
        page.locator("#proposalThreshold").fill("60")
        expect(page.locator("#apply")).to_be_disabled()
        mode["missing_model"] = True
        page.goto("about:blank")
        page.goto(url)
        expect(page.locator("#preview")).to_be_enabled(timeout=30000)
        expect(proposals).to_be_disabled()
        mode.update(missing_model=False, mock=True)
        page.goto("about:blank")
        page.goto(url)
        expect(proposals).to_be_enabled(timeout=30000)
        proposals.click()
        page.locator("#preview").click()
        expect(page.locator("#apply")).to_be_enabled(timeout=120000)
        page.locator("#apply").click()
        expect(page.locator("#selectMask")).to_be_visible()
        expect(page.locator("#selectMask")).to_be_enabled()
        expect(page.locator("#opacitySettings")).to_be_hidden()
        expect(page.locator("#toggleLayer")).to_be_hidden()
        count = len(runs)
        page.evaluate("window.rejectSelection = true")
        page.locator("#selectMask").click()
        expect(page.locator("#message")).to_contain_text("Empty edited mask test")
        expect(proposals).to_have_attribute("aria-pressed", "true")
        page.evaluate("window.rejectSelection = false")
        page.locator("#selectMask").click()
        expect(page.locator('[data-module="heal"]')).to_have_attribute("aria-pressed", "true")
        expect(page.locator("#apply")).to_be_disabled()
        expect(page.locator("#preview")).to_be_enabled()
        calls = page.evaluate("window.hostCalls")
        assert calls[-1] == {"method": "layerAction", "args": {"docID": 123, "layerID": 456, "action": "selection"}}
        assert len(runs) == count and all(run["options"]["module"] == "defect_mask" for run in runs)
        assert not errors, errors
        browser.close()
    output = {"real_browser_inference": True, "image_unchanged": True, "download_is_mask": True,
              "missing_model_button_disabled": True, "threshold_invalidates_preview": True,
              "mocked_cep_ui_only": {"edited_mask_action": True, "failed_action_preserves_mode": True,
                                     "requires_separate_heal_preview": True},
              "javascript_errors": errors, "blocked_external_hosts": sorted(set(external)), "runs": runs}
    (args.output / "verification.json").write_text(json.dumps(output, indent=2), encoding="utf-8")
    print("PASS: real local browser proposals; mask download; dependency/threshold controls; mocked CEP transitions; no automatic Heal.")


if __name__ == "__main__":
    main()
