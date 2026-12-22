"""Verify saved pixels and build a local, complete-cohort continuation review."""
import json
import shutil
from urllib.parse import urlparse

import numpy as np
from PIL import Image
from playwright.sync_api import sync_playwright

from beautystudio.model_store import ROOT, digest
from scripts.evaluate_local_repair import BASELINE, cases
from scripts.evaluate_repair_texture import OUTPUT, SUMMARY, checked, flat_cases
from scripts.review_local_repair import figure, page
from training.data import read_rgb
from training.local_repair import observations
from training.train_local_repair import DATA


def verified(record, source, holes):
    filename = OUTPUT / record["path"]
    assert digest(filename) == record["result_sha256"]
    result = read_rgb(filename)
    measured = observations(source, result, holes)
    measured["missing_max_rgb8"] = int(np.abs(result.astype(np.int16) - source)[holes].max())
    assert measured == record["metrics"]
    return result


def run():
    plan, _, manifest = checked()
    report = json.loads(SUMMARY.read_text(encoding="utf-8"))
    assert report["completed"] and digest(OUTPUT / "report.json") == report["report_sha256"]
    base = json.loads((BASELINE / "report.json").read_text(encoding="utf-8"))
    assert digest(BASELINE / "report.json") == plan["baseline_report_sha256"]
    directory = ROOT / ".artifacts/native-repair-texture-review-v1"
    directory.mkdir(exist_ok=False)
    shutil.copyfile(DATA / "EasyPortrait-en.pdf", directory / "EasyPortrait-en.pdf")
    (directory / "dataset-provenance.json").write_text(json.dumps(manifest["dataset"], indent=2), encoding="utf-8")
    note = ('<p class="note">EasyPortrait · Alexander Kapitanov, Karina Kvanchiani и участники. Собственная публичная лицензия EasyPortrait. '
            '64 исходных фрагмента от 32 проверочных участников, ранее использовавшихся при разработке. '
            'Восстановление искусственно скрытых пикселей: это не эталоны косметической ретуши. '
            'Показан первый из трёх скрытых участков каждого случая: исходные 64×64 пикселя с увеличением ×4. '
            'Все 192 маски включены, все три участка каждой маски проверены численно. '
            'continuation — прежняя функция потерь; energy — дополнительный штраф за потерю мелких перепадов. '
            'Число в названии — дополнительные шаги после исходных 6000. Выбор лучших точек выполнен по этой же проверочной выборке.</p>')
    footer = '<p><a href="../EasyPortrait-en.pdf">Лицензия</a> · <a href="../dataset-provenance.json">Происхождение данных</a> · <a href="../index.html">Все сравнения</a></p>'
    index = [note, '<p><a href="flat/index.html">Контроль искусственной зернистости: ровные заливки</a></p><ul>']
    pages, verified_count, baseline_count = [], 0, 0
    selections = {selection["name"]: {(row["id"], row["radius"]): row for row in selection["rows"]} for selection in report["selections"]}
    base_rows = {(row["id"], row["radius"]): row for row in base["rows"]}
    current_id, body, count = None, [], 0
    for row, case, source, holes in cases(manifest):
        if current_id != row["id"]:
            if current_id is not None:
                (directory / current_id / "index.html").write_text(page(current_id, ''.join(body) + footer), encoding="utf-8")
                pages.append({"path": current_id + "/index.html", "images": count})
            current_id, body, count = row["id"], [note], 0
            (directory / current_id).mkdir()
            index.append(f'<li><a href="{current_id}/index.html">{current_id}</a></li>')
        radius = case["radius"]
        key = (current_id, radius)
        path = BASELINE / current_id / f"{radius}.png"
        assert digest(path) == base_rows[key]["result_sha256"]
        lama = read_rgb(path)
        assert observations(source, lama, holes) == base_rows[key]["metrics"]
        baseline_count += 1
        hidden = source.copy()
        hidden[holes] = 0
        items = [("original", source, "Исходные пиксели"), ("hidden", hidden, "Скрытый участок"), ("lama", lama, "LaMa")]
        for name, records in selections.items():
            items.append((name, verified(records[key], source, holes), name))
            verified_count += 1
        cx, cy = case["centers_xy"][0]
        x, y = int(np.clip(cx - 32, 0, 448)), int(np.clip(cy - 32, 0, 448))
        body.append(f'<h2>Радиус {radius} px</h2><div class="row detail">')
        for name, rgb, title in items:
            filename = f"{radius}-{name}.png"
            Image.fromarray(rgb[y:y + 64, x:x + 64]).save(directory / current_id / filename)
            body.append(figure(filename, title))
            count += 1
        body.append('</div>')
    (directory / current_id / "index.html").write_text(page(current_id, ''.join(body) + footer), encoding="utf-8")
    pages.append({"path": current_id + "/index.html", "images": count})
    folder = directory / "flat"
    folder.mkdir()
    flat = ['<p>Ровные RGB-заливки без исходной текстуры. Любые новые перепады внутри маски являются артефактами. '
            'Шесть цветов × три радиуса; эти проверки не использовались для выбора контрольных точек. Фрагменты 64×64 увеличены ×4.</p>']
    count = 0
    flat_groups = {group["name"]: {row["id"]: row for row in group["rows"]} for group in report["flat_controls"]}
    for identifier, colour, radius, source, holes in flat_cases(plan["flat_controls"]):
        flat.append(f'<h2>{identifier} · RGB {colour}</h2><div class="row detail">')
        items = [("original", source, "Исходная заливка")]
        for name, records in flat_groups.items():
            record = records[identifier]
            items.append((name, verified(record, source, holes), name + f' · ошибка {record["metrics"]["missing_mae_rgb8"]:.2f}'))
            verified_count += 1
        for name, rgb, title in items:
            filename = f"{identifier}-{name}.png"
            Image.fromarray(rgb[96:160, 96:160]).save(folder / filename)
            flat.append(figure(filename, title))
            count += 1
        flat.append('</div>')
    (folder / "index.html").write_text(page('Контроль искусственной текстуры', ''.join(flat) + footer), encoding="utf-8")
    pages.append({"path": "flat/index.html", "images": count})
    index.append('</ul><p><a href="EasyPortrait-en.pdf">Лицензия</a> · <a href="dataset-provenance.json">Происхождение данных</a></p>')
    (directory / "index.html").write_text(page('Восстановление кожи: контроль функции потерь', ''.join(index)), encoding="utf-8")
    pages.append({"path": "index.html", "images": 0})
    errors, remote, total = [], [], 0
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(channel="msedge", headless=True)
        tab = browser.new_page(viewport={"width": 1300, "height": 1100})
        tab.on("pageerror", lambda error: errors.append(str(error)))
        def intercept(route):
            parsed = urlparse(route.request.url)
            if parsed.scheme in ("http", "https"):
                remote.append(parsed.netloc)
                route.abort()
            else:
                route.continue_()
        tab.route("**/*", intercept)
        for index, record in enumerate(pages):
            path = directory / record["path"]
            tab.goto(path.as_uri(), wait_until="load")
            images = tab.locator("img").evaluate_all("nodes => nodes.map(n => n.complete && n.naturalWidth === 64)")
            assert len(images) == record["images"] and all(images)
            total += len(images)
            for href in tab.locator("a").evaluate_all("nodes => nodes.map(n => n.getAttribute('href'))"):
                target = (path.parent / href).resolve()
                assert target.is_relative_to(directory) and target.is_file()
            if index == 0:
                tab.locator("h2").nth(2).evaluate("node => node.scrollIntoView({block:'start'})")
                tab.screenshot(path=str(directory / "first-large-mask.png"))
            if record["path"] == "flat/index.html":
                tab.locator("h2").nth(2).evaluate("node => node.scrollIntoView({block:'start'})")
                tab.screenshot(path=str(directory / "flat-large-mask.png"))
        browser.close()
    assert not errors and not remote
    result = {"pages_loaded": len(pages), "images_loaded": total, "verified_new_compositions": verified_count,
              "verified_baseline_compositions": baseline_count, "javascript_errors": errors, "external_requests": remote,
              "summary_sha256": digest(SUMMARY), "code_sha256": digest(ROOT / "scripts/review_repair_texture.py"),
              "professional_quality_verified": False}
    (directory / "report.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    with (ROOT / "docs/results/native-repair-texture-browser-v1.json").open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2)
    print(json.dumps(result))


if __name__ == "__main__":
    run()
