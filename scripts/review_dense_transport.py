"""Recompute dense donor labels, verify compositions, and render all development cases locally."""
import json
import shutil
from urllib.parse import urlparse

import numpy as np
from PIL import Image
from playwright.sync_api import sync_playwright

from beautystudio.model_store import ROOT, digest
from scripts.diagnose_dense_transport import checked, OUTPUT, SUMMARY, FOCUS_OUTPUT, FOCUS_SUMMARY
from scripts.evaluate_local_repair import BASELINE, cases
from scripts.review_local_repair import figure, page
from training.data import local_path, read_rgb
from training.dense_transport import candidates
from training.local_repair import observations
from training.repair_transport import target_costs, compose, boundary_observations
from training.train_local_repair import DATA

DIRECTORY = ROOT / ".artifacts/native-dense-transport-review-v1"


def run():
    plan, manifest = checked()
    summary = json.loads(SUMMARY.read_text(encoding="utf-8"))
    assert summary["completed"] and digest(OUTPUT / "report.json") == summary["report_sha256"]
    report = json.loads((OUTPUT / "report.json").read_text(encoding="utf-8"))
    components = {(c["id"], c["radius"]): c["components"] for c in report["cases"]}
    records = {(r["id"], r["radius"], r["mode"]): r for r in report["rows"]}
    base = json.loads((BASELINE / "report.json").read_text(encoding="utf-8"))
    base_rows = {(r["id"], r["radius"]): r for r in base["rows"]}
    focus = json.loads(FOCUS_SUMMARY.read_text(encoding="utf-8"))
    selected = next(r for r in focus["selections"] if r["variant"] == "focused")
    parent = next(r for r in selected["runtime"] if r["name"] == "onnx-dml")
    parent_rows = {(r["id"], r["radius"]): r for r in parent["rows"]}
    labels = {"boundary": "Расширенный поиск · по границе", "neural-frozen": "Расширенный поиск · прежняя нейросеть",
              "target-cost": "Недоступный при работе эталон · RGB/перепады", "target-texture-constrained": "Недоступный при работе эталон · ограничение текстуры"}
    worst = sorted([r for r in report["rows"] if r["mode"] == "neural-frozen"],
                   key=lambda r: (-(r["metrics"]["missing_mae_rgb8"] - base_rows[(r["id"], r["radius"])]["metrics"]["missing_mae_rgb8"]), r["id"], r["radius"]))[:3]
    worst_keys = {(r["id"], r["radius"]) for r in worst}
    DIRECTORY.mkdir(exist_ok=False)
    (DIRECTORY / "worst").mkdir()
    shutil.copyfile(DATA / "EasyPortrait-en.pdf", DIRECTORY / "EasyPortrait-en.pdf")
    (DIRECTORY / "dataset-provenance.json").write_text(json.dumps(manifest["dataset"], indent=2), encoding="utf-8")
    note = ('<p class="note">EasyPortrait · Alexander Kapitanov, Karina Kvanchiani и участники. Собственная публичная лицензия EasyPortrait. '
            '192 прежние development-маски, 64 фрагмента от 32 участников; это не независимый финальный тест и не профессиональные пары ретуши. '
            'Нейросеть из 0.42 не переобучалась. Изменён набор доступных доноров: до 288 смещений вместо 24. '
            'Последние два столбца используют скрытые эталонные пиксели: это диагностический предел данного набора, недоступный при работе с новой фотографией. '
            'Основные страницы показывают первый из трёх компонентов, 64×64 с увеличением ×4 ближайшим соседом; численно проверены все компоненты.</p>')
    footer = '<p><a href="../index.html">Все случаи</a> · <a href="../worst/index.html">Наибольшие ошибки</a> · <a href="../EasyPortrait-en.pdf">Лицензия</a> · <a href="../dataset-provenance.json">Происхождение данных</a></p>'
    index = [note, '<p><a href="worst/index.html">Три наибольшие ошибки нейросети относительно LaMa</a></p><ul>']
    pages, body, worst_sections, current, count = [], [], {}, None, 0
    verified, verified_labels, old_infeasible, new_infeasible = 0, 0, 0, 0
    worst_records = []
    for row, case, source, holes in cases(manifest):
        key = row["id"], case["radius"]
        path = local_path(DATA, row["skin"])
        assert digest(path) == row["skin_sha256"]
        groups = candidates(source, holes, np.asarray(Image.open(path)) > 0)
        recorded = components[key]
        for group, record in zip(groups, recorded):
            assert record["origin_xy"] == list(group.origin_xy) and record["offsets_xy"] == group.offsets_xy
            independent = target_costs(source, group)
            assert np.array_equal(independent, np.asarray(record["target_costs"], np.float32))
            x, y = group.origin_xy
            ratios, feasible = [], []
            for i, donor in enumerate(group.donors):
                metric = observations(source[y:y + 48, x:x + 48], donor, group.support)
                ratio = metric["gradient_energy_ratio"]
                ratios.append(ratio)
                if (ratio is not None and .85 <= ratio <= 1.15) or (metric["target_gradient_rgb8"] == 0 and metric["result_gradient_rgb8"] == 0):
                    feasible.append(i)
            assert record["gradient_energy_ratios"] == ratios and record["feasible_candidates"] == feasible
            n = record["legacy_candidates"]
            assert independent.min() <= independent[:n].min()
            old_infeasible += int(not any(i < n for i in feasible))
            new_infeasible += int(not feasible)
            assert np.max(np.abs(np.asarray(record["cpu_scores"]) - record["dml_scores"])) < .001
            assert int(np.argmax(record["cpu_scores"])) == int(np.argmax(record["dml_scores"]))
            verified_labels += len(group.donors)
        hidden = source.copy()
        hidden[holes] = 0
        items = [("original", source, "Исходные пиксели"), ("hidden", hidden, "Скрытый участок")]
        for name, folder, item, title in (("lama", BASELINE, base_rows[key], "LaMa"),
                                         ("sparse", FOCUS_OUTPUT / selected["name"] / "onnx-dml", parent_rows[key], "Прежние доноры · та же нейросеть")):
            path = folder / key[0] / f'{key[1]}.png'
            assert digest(path) == item["result_sha256"]
            items.append((name, read_rgb(path), title))
        for mode in plan["modes"]:
            record = records[(*key, mode)]
            predicted_choices = []
            for c in recorded:
                cost = c["target_costs"]
                choice = {"boundary": int(np.argmin(c["boundary_scores"])), "neural-frozen": int(np.argmax(c["dml_scores"])),
                          "target-cost": int(np.argmin(cost)),
                          "target-texture-constrained": min(c["feasible_candidates"], key=lambda i: cost[i]) if c["feasible_candidates"] else int(np.argmin(cost))}[mode]
                predicted_choices.append(choice)
            assert predicted_choices == record["choices"]
            path = OUTPUT / mode / key[0] / f'{key[1]}.png'
            assert digest(path) == record["result_sha256"]
            actual = read_rgb(path)
            assert np.array_equal(actual, compose(source, groups, predicted_choices))
            metrics = {**observations(source, actual, holes), **boundary_observations(source, actual, holes)}
            assert metrics == record["metrics"] and metrics["outside_max_rgb8"] == 0
            items.append((mode, actual, labels[mode]))
            verified += 1
        def details(folder, prefix, component):
            group = groups[component]
            ys, xs = np.nonzero(group.support)
            x = int(np.clip(group.origin_xy[0] + (xs.min() + xs.max()) // 2 - 32, 0, 448))
            y = int(np.clip(group.origin_xy[1] + (ys.min() + ys.max()) // 2 - 32, 0, 448))
            figures = []
            for name, rgb, title in items:
                filename = f'{prefix}-{name}.png'
                Image.fromarray(rgb[y:y + 64, x:x + 64]).save(folder / filename)
                figures.append(figure(filename, title))
            return '<div class="row detail">' + ''.join(figures) + '</div>'
        if current != key[0]:
            if current is not None:
                (DIRECTORY / current / "index.html").write_text(page(current, ''.join(body) + footer), encoding="utf-8")
                pages.append({"path": current + "/index.html", "images": count})
            current, body, count = key[0], [note], 0
            (DIRECTORY / current).mkdir()
            index.append(f'<li><a href="{current}/index.html">{current}</a></li>')
        body.append(f'<h2>Радиус {key[1]} px</h2>' + details(DIRECTORY / current, str(key[1]), 0))
        count += len(items)
        if key in worst_keys:
            arrays = {name: rgb for name, rgb, _ in items}
            errors = []
            for group in groups:
                x, y = group.origin_xy
                maes = [float(np.abs(arrays[name][y:y + 48, x:x + 48].astype(np.int16) - source[y:y + 48, x:x + 48])[group.support].mean()) for name in ("neural-frozen", "lama")]
                errors.append(maes[0] - maes[1])
            component = int(np.argmax(errors))
            delta = records[(*key, "neural-frozen")]["metrics"]["missing_mae_rgb8"] - base_rows[key]["metrics"]["missing_mae_rgb8"]
            worst_records.append({"id": key[0], "radius": key[1], "component": component, "case_mae_delta_rgb8": delta, "component_mae_delta_rgb8": errors[component]})
            worst_sections[key] = (f'<h2>{key[0]} · радиус {key[1]} · компонент {component + 1}</h2><p>Увеличение MAE относительно LaMa: {delta:.3f}; показанный компонент {errors[component]:.3f} RGB8.</p>'
                                   + details(DIRECTORY / "worst", f'{key[0]}-{key[1]}', component))
    assert verified == 768 and verified_labels == report["candidate_count"]
    assert new_infeasible == report["no_texture_feasible_components"]
    (DIRECTORY / current / "index.html").write_text(page(current, ''.join(body) + footer), encoding="utf-8")
    pages.append({"path": current + "/index.html", "images": count})
    worst_body = note + '<p>Список составлен после расчёта на той же development-выборке. Известный эталон использован только для обзора ошибок; это не оценка уверенности при инференсе.</p>'
    worst_body += ''.join(worst_sections[(r["id"], r["radius"])] for r in worst)
    (DIRECTORY / "worst/index.html").write_text(page('Расширенный поиск: наибольшие ошибки', worst_body + footer), encoding="utf-8")
    pages.append({"path": "worst/index.html", "images": 24})
    (DIRECTORY / "index.html").write_text(page('Расширенный поиск фрагментов кожи', ''.join(index) + '</ul><p><a href="EasyPortrait-en.pdf">Лицензия</a></p>'), encoding="utf-8")
    pages.append({"path": "index.html", "images": 0})
    errors, remote, total = [], [], 0
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(channel="msedge", headless=True)
        tab = browser.new_page(viewport={"width": 1300, "height": 1100})
        tab.on("pageerror", lambda error: errors.append(str(error)))
        def intercept(route):
            if urlparse(route.request.url).scheme in ("http", "https"):
                remote.append(urlparse(route.request.url).netloc)
                route.abort()
            else:
                route.continue_()
        tab.route("**/*", intercept)
        for i, record in enumerate(pages):
            path = DIRECTORY / record["path"]
            tab.goto(path.as_uri(), wait_until="load")
            valid = tab.locator("img").evaluate_all("nodes => nodes.map(n => n.complete && n.naturalWidth === 64)")
            assert len(valid) == record["images"] and all(valid)
            total += len(valid)
            for href in tab.locator("a").evaluate_all("nodes => nodes.map(n => n.getAttribute('href'))"):
                target = (path.parent / href).resolve()
                assert target.is_relative_to(DIRECTORY) and target.is_file()
            if i == 0:
                for section, title in ((0, "first-small-mask"), (2, "first-large-mask")):
                    tab.locator("h2").nth(section).evaluate("node => node.scrollIntoView({block:'start'})")
                    tab.screenshot(path=str(DIRECTORY / (title + ".png")))
            if record["path"] == "worst/index.html":
                tab.locator("h2").nth(0).evaluate("node => node.scrollIntoView({block:'start'})")
                tab.screenshot(path=str(DIRECTORY / "worst.png"))
        browser.close()
    assert not errors and not remote
    result = {"pages_loaded": len(pages), "images_loaded": total, "verified_images_and_metrics": verified,
              "independently_verified_candidate_costs_and_texture": verified_labels,
              "sparse_no_texture_feasible_components": old_infeasible, "dense_no_texture_feasible_components": new_infeasible,
              "worst_cases": worst_records, "summary_sha256": digest(SUMMARY), "external_requests": remote,
              "javascript_errors": errors, "code_sha256": digest(ROOT / "scripts/review_dense_transport.py"), "professional_quality_verified": False}
    (DIRECTORY / "report.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    with (ROOT / "docs/results/dense-transport-browser-v1.json").open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2)
    print(json.dumps(result))


if __name__ == "__main__":
    run()
