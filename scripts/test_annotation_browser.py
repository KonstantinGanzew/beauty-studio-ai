"""Exercise the local mask editor on synthetic fixtures; inspect real queues read-only."""
import argparse
import json
import secrets
import socket
import threading
import time
from pathlib import Path
from urllib.parse import urlsplit

import uvicorn
from playwright.sync_api import expect, sync_playwright

from training.annotate import create_app
from training.annotation import AnnotationStore


def check(workspace, output, exercise, proposals=None):
    store = AnnotationStore(workspace, proposals)
    if exercise and store.manifest["dataset"]["id"] != "synthetic-editor-test":
        raise ValueError("Automated mask edits are allowed only on the synthetic editor fixture.")
    if exercise and any(store.get(key)["revision"] for key in store.rows):
        raise ValueError("Use a new synthetic fixture directory for a repeatable editor test.")
    token = secrets.token_urlsafe(32)
    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))
    url = f"http://127.0.0.1:{listener.getsockname()[1]}"
    server = uvicorn.Server(uvicorn.Config(create_app(store, token), log_level="warning", access_log=False))
    thread = threading.Thread(target=lambda: server.run(sockets=[listener]), daemon=True)
    thread.start()
    deadline = time.monotonic() + 10
    while not server.started:
        if not thread.is_alive() or time.monotonic() > deadline:
            raise RuntimeError("Annotation test service did not start.")
        time.sleep(0.05)
    errors, remote, failed, blocked = [], [], [], []
    output.mkdir(parents=True, exist_ok=True)
    try:
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(channel="msedge", headless=True)
            page = browser.new_page(viewport={"width": 1320, "height": 1050})
            def network_boundary(route):
                target = route.request.url
                if target.startswith(("http://", "https://")) and not target.startswith(url + "/"):
                    blocked.append(urlsplit(target).hostname)
                    route.abort()
                else:
                    route.continue_()
            page.route("**/*", network_boundary)
            page.on("pageerror", lambda error: errors.append(str(error)))
            page.on("request", lambda request: remote.append(urlsplit(request.url).hostname)
                    if request.url.startswith(("http://", "https://"))
                    and not request.url.startswith(url + "/") else None)
            page.on("requestfailed", lambda request: failed.append(request.failure)
                    if request.url.startswith(url + "/") else None)
            page.goto(url + "/#" + token)
            expect(page.locator("#saveDraft")).to_be_enabled(timeout=30000)
            assert page.url == url + "/"
            expect(page.locator("#imageSelect option")).to_have_count(len(store.rows))
            expect(page.locator("#photo")).to_have_js_property("complete", True)
            if exercise:
                identifier = next(iter(store.rows))
                page.locator("#radius").fill("2")
                page.locator("#reviewer").fill("automated-fixture-test")

                def click_native(x, y):
                    rect = page.locator("#mask").bounding_box()
                    page.mouse.click(rect["x"] + x / 64 * rect["width"],
                                     rect["y"] + y / 48 * rect["height"])

                click_native(16, 12)
                page.locator("#tool").select_option("2")
                click_native(48, 30)
                page.locator("#undo").click()
                expect(page.locator("#statistics")).to_contain_text("сохранить: 0 px")
                page.locator("#redo").click()
                page.locator("#saveDraft").click()
                expect(page.locator("#status")).to_contain_text("Сохранено локально")
                saved = store.get(identifier)
                assert {run[2] for run in saved["runs"]} == {1, 2} and saved["status"] == "draft"
                page.reload()
                expect(page.locator("#saveDraft")).to_be_enabled()
                expect(page.locator("#statistics")).to_contain_text("ревизия 1")
                page.locator("#saveReviewed").click()
                expect(page.locator("#status")).to_contain_text("full-image review")
                page.locator("#complete").check()
                page.locator("#saveReviewed").click()
                expect(page.locator("#status")).to_contain_text("Завершено")
                assert store.get(identifier)["complete"] is True
                # Another writer wins first; stale page must not overwrite that revision.
                external = store.get(identifier)
                external["note"] = "Second writer: synthetic concurrency test"
                store.save(identifier, external)
                page.locator("#note").fill("Stale change")
                page.locator("#saveDraft").click()
                expect(page.locator("#status")).to_contain_text("Revision conflict")
                assert store.get(identifier)["note"] == external["note"]
                page.on("dialog", lambda dialog: dialog.accept())
                page.reload()
                expect(page.locator("#saveDraft")).to_be_enabled()
                # Painting at 200% must still address native pixels, and resets review confirmation.
                page.locator("#zoom").select_option("2")
                page.locator("#tool").select_option("0")
                click_native(16, 12)
                expect(page.locator("#complete")).not_to_be_checked()
                page.locator("#saveDraft").click()
                expect(page.locator("#status")).to_contain_text("Сохранено локально")
                assert all(run[2] == 2 for run in store.get(identifier)["runs"])
                if proposals:
                    # Preserve a manually protected patch inside the synthetic hint.
                    page.locator("#tool").select_option("2")
                    click_native(16, 12)
                    before = page.evaluate("Array.from(labels)")
                    revision = store.get(identifier)["revision"]
                    page.locator("#complete").check()
                    page.locator("#loadProposal").click()
                    expect(page.locator("#status")).to_contain_text("Разметка и статус проверки не изменены")
                    assert page.evaluate("Array.from(labels)") == before
                    expect(page.locator("#complete")).to_be_checked()
                    assert store.get(identifier)["revision"] == revision
                    pixel = page.evaluate("""() => {
                      const p = proposalMask.findIndex((value, i) => value && !labels[i]);
                      if (p < 0) throw new Error('No unoccupied proposal pixel');
                      return Array.from(context.getImageData(p % state.width, Math.floor(p / state.width), 1, 1).data);
                    }""")
                    assert pixel[2] > pixel[0] > pixel[1]  # Purple hint; hand labels have priority.
                    page.locator("#proposalThreshold").fill("95")
                    page.locator("#loadProposal").click()
                    expect(page.locator("#status")).to_contain_text("Разметка и статус проверки не изменены")
                    page.locator("#importProposal").click()
                    expect(page.locator("#status")).to_contain_text("Нет новых свободных")
                    expect(page.locator("#complete")).to_be_checked()
                    page.locator("#proposalThreshold").fill("50")
                    page.locator("#loadProposal").click()
                    expect(page.locator("#status")).to_contain_text("Разметка и статус проверки не изменены")
                    page.locator("#importProposal").click()
                    expect(page.locator("#complete")).not_to_be_checked()
                    after = page.evaluate("Array.from(labels)")
                    assert all(after[i] == 2 for i, value in enumerate(before) if value == 2)
                    assert after.count(1) > before.count(1)
                    page.locator("#undo").click()
                    assert page.evaluate("Array.from(labels)") == before
                    page.locator("#redo").click()
                    assert page.evaluate("Array.from(labels)") == after
                    page.locator("#saveDraft").click()
                    expect(page.locator("#status")).to_contain_text("Сохранено локально")
                    saved = store.get(identifier)
                    assert saved["status"] == "draft" and not saved["complete"]
                    assert len(saved["model_assistance"]) == 1
                    page.reload()
                    expect(page.locator("#saveDraft")).to_be_enabled()
                    assert page.evaluate("state.model_assistance.length") == 1
            else:
                # Verify every supplied photo decodes, without producing real-world labels.
                for i, row in enumerate(store.rows.values()):
                    page.locator("#imageSelect").select_option(str(i))
                    expect(page.locator("#position")).to_contain_text(f"{i + 1} / {len(store.rows)}")
                    expect(page.locator("#photo")).to_have_js_property("naturalWidth", row["width"])
                    expect(page.locator("#saveDraft")).to_be_enabled()
                    if proposals and row["id"] in store.proposals.rows:
                        previous = store.get(row["id"])
                        page.locator("#loadProposal").click()
                        expect(page.locator("#status")).to_contain_text("Разметка и статус проверки не изменены")
                        assert store.get(row["id"]) == previous
                page.locator("#imageSelect").select_option("0")
                expect(page.locator("#position")).to_contain_text(f"1 / {len(store.rows)}")
                if proposals:
                    page.locator("#loadProposal").click()
                    expect(page.locator("#status")).to_contain_text("Разметка и статус проверки не изменены")
            page.locator("#zoom").select_option("fit")
            page.locator("#overlay").uncheck()
            expect(page.locator("#mask")).to_be_hidden()
            page.locator("#overlay").check()
            expect(page.locator("#mask")).to_be_visible()
            page.screenshot(path=str(output / "editor.png"), full_page=True)
            assert not errors, errors
            assert set(remote) <= set(blocked)
            # This workstation's antivirus injects a script into HTTP pages. Its requests
            # are blocked in this test context, without changing system protection settings.
            assert set(remote) <= {"me.kis.v2.scr.kaspersky-labs.com"}, remote
            assert not failed, failed
            browser.close()
    finally:
        server.should_exit = True
        thread.join(timeout=10)
        listener.close()
    report = {"status": "passed", "images": len(store.rows), "synthetic_edits_exercised": exercise,
              "real_photos_modified": False, "javascript_errors": errors,
              "external_requests_allowed": 0, "blocked_environment_hosts": sorted(set(blocked)),
              "checks": ["image decoding", "zoom", "overlay toggle", "local authentication"]}
    if exercise:
        report["checks"] += ["exclusive defect/protected brush", "native coordinates at 200%",
                             "undo/redo", "draft save/reload", "review confirmation",
                             "stale revision rejection", "erasing resets completed review"]
    if proposals:
        report["checks"].append("read-only neural proposal overlay")
        if exercise:
            report["checks"] += ["proposal threshold", "protected pixels survive proposal import",
                                 "import resets review", "undo/redo proposal import", "assistance provenance persists"]
    (output / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workspace", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--exercise-fixture", action="store_true")
    parser.add_argument("--proposals", type=Path)
    args = parser.parse_args()
    check(args.workspace, args.output, args.exercise_fixture, args.proposals)
