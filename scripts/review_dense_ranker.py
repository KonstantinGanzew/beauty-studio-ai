"""Verify all pixels and inspect the largest reconstruction regressions, without selecting models from them."""
import json
import shutil
from urllib.parse import urlparse

import numpy as np
from PIL import Image
from playwright.sync_api import sync_playwright

from beautystudio.model_store import ROOT, digest
from scripts.diagnose_dense_transport import OUTPUT as CLASSICAL
from scripts.evaluate_dense_ranker import OUTPUT, SUMMARY, checked
from scripts.evaluate_local_repair import BASELINE
from scripts.diagnose_dense_transport import OUTPUT as PARENT
from scripts.review_local_repair import figure, page
from training.local_repair import observations
from training.repair_transport import boundary_observations
from training.train_local_repair import DATA
from training.train_dense_ranker_v2 import load_cache


def run():
    plan, _, manifest = checked(verify_cache=False)
    summary = json.loads(SUMMARY.read_text(encoding="utf-8"))
    assert summary["completed"] and digest(OUTPUT / "report.json") == summary["report_sha256"]
    report = json.loads((OUTPUT / "report.json").read_text(encoding="utf-8"))
    data, _, _, validation = load_cache(manifest)
    directory = ROOT / ".artifacts/native-dense-ranking-review-v1"
    directory.mkdir(exist_ok=False)
    shutil.copyfile(DATA / "EasyPortrait-en.pdf", directory / "EasyPortrait-en.pdf")
    (directory / "dataset-provenance.json").write_text(json.dumps(manifest["dataset"], indent=2), encoding="utf-8")
    selected_records, verified = {}, 0
    for selection in report["selections"]:
        for runtime in selection["runtime"]:
            records = {(row["id"], row["radius"]): row for row in runtime["rows"]}
            if runtime["name"] == "onnx-dml":
                selected_records[selection["name"]] = records
            for case, source, holes in validation:
                row = records[(case["id"], case["radius"])]
                path = OUTPUT / selection["name"] / runtime["name"] / row["id"] / f'{row["radius"]}.png'
                assert digest(path) == row["result_sha256"]
                actual = np.asarray(Image.open(path).convert("RGB"))
                expected = source.copy()
                for index, choice in zip(case["group_indices"], row["choices"]):
                    group = manifest["groups"][index]
                    scores = runtime["group_scores"][str(index)]
                    assert len(scores) == group["count"] and choice == int(np.argmax(scores))
                    features = data[group["start"] + choice]
                    support = features[6] > 0
                    x, y = group["origin_xy"]
                    expected[y:y + 48, x:x + 48][support] = features[3:6].transpose(1, 2, 0)[support]
                assert np.array_equal(actual, expected)
                measured = {**observations(source, actual, holes), **boundary_observations(source, actual, holes)}
                assert measured == row["metrics"] and measured["outside_max_rgb8"] == 0
                error = np.abs(actual.astype(np.int16) - source)[holes]
                assert row["local_error"] == {"maximum_channel_error_rgb8": int(error.max()), "p95_channel_error_rgb8": float(np.quantile(error, .95))}
                verified += 1
    assert verified == len(report["selections"]) * 576
    primary = {selection["variant"]: selected_records[selection["name"]] for selection in report["selections"] if "best_step" in selection["selectors"]}
    paired_subjects = {}
    for case, _, _ in validation:
        key = (case["id"], case["radius"])
        subject = manifest["groups"][case["group_indices"][0]]["subject_id"]
        delta = primary["texture"][key]["metrics"]["missing_mae_rgb8"] - primary["cost"][key]["metrics"]["missing_mae_rgb8"]
        paired_subjects.setdefault(subject, []).append(delta)
    paired_subjects = [{"subject_id": subject, "cases": len(values), "mean_texture_minus_cost_mae_rgb8": float(np.mean(values))}
                       for subject, values in sorted(paired_subjects.items())]
    assert len(paired_subjects) == 32 and all(row["cases"] == 6 for row in paired_subjects)
    baseline = json.loads((BASELINE / "report.json").read_text(encoding="utf-8"))
    baseline_records = {(row["id"], row["radius"]): row for row in baseline["rows"]}
    classical = json.loads((CLASSICAL / "report.json").read_text(encoding="utf-8"))
    classical_records = {(row["id"], row["radius"]): row for row in classical["rows"] if row["mode"] == "boundary"}
    parent = json.loads((PARENT / "report.json").read_text(encoding="utf-8"))
    parent_records = {(row["id"], row["radius"]): row for row in parent["rows"] if row["mode"] == "neural-frozen"}

    def images(case, source, holes):
        hidden = source.copy()
        hidden[holes] = 0
        key = (case["id"], case["radius"])
        items = [("original", source, "Исходные пиксели"), ("hidden", hidden, "Скрытый участок")]
        for name, folder, records, title in (("lama", BASELINE, baseline_records, "LaMa"),
                                              ("parent", PARENT / "neural-frozen", parent_records, "Расширенный поиск · исходная сеть"),
                                              ("classical", CLASSICAL / "boundary", classical_records, "Подбор по границе · без обучения")):
            path = folder / case["id"] / f'{case["radius"]}.png'
            assert digest(path) == records[key]["result_sha256"]
            items.append((name, np.asarray(Image.open(path).convert("RGB")), title))
        for selection in report["selections"]:
            path = OUTPUT / selection["name"] / "onnx-dml" / case["id"] / f'{case["radius"]}.png'
            assert digest(path) == selected_records[selection["name"]][key]["result_sha256"]
            label = "Обычная стоимость" if selection["variant"] == "cost" else "Ограничение текстуры"
            if selection["step"] == 0:
                label += " · лучший результат: исходные веса"
            items.append((selection["name"], np.asarray(Image.open(path).convert("RGB")), f'{label} · +{selection["step"]} шагов'))
        return items

    def window(index):
        group = manifest["groups"][index]
        ys, xs = np.nonzero(data[group["start"]][6])
        cx = group["origin_xy"][0] + (xs.min() + xs.max()) // 2
        cy = group["origin_xy"][1] + (ys.min() + ys.max()) // 2
        return int(np.clip(cx - 32, 0, 448)), int(np.clip(cy - 32, 0, 448))

    note = ('<p class="note">EasyPortrait · Alexander Kapitanov, Karina Kvanchiani и участники. Собственная публичная лицензия EasyPortrait. '
            'Восстановление исходных скрытых пикселей, не профессиональные эталоны косметической ретуши. '
            'Прежние 192 проверочные маски, 64 фрагмента от 32 участников; это development-выборка. '
            'Два продолжения из одинакового состояния, одинаковые учебные примеры, полный FP32. '
            'Пометка +0 означает, что лучшим осталось состояние до обучения; это не улучшенные обученные веса. '
            'В основных страницах показан первый из трёх компонентов, 64×64 с увеличением ×4; все три проверены численно. '
            'Нейросеть выбирает наблюдаемые фрагменты, согласование границы является классическим этапом.</p>')
    footer = '<p><a href="../index.html">Все сравнения</a> · <a href="../worst/index.html">Наибольшие ошибки относительно LaMa</a> · <a href="../EasyPortrait-en.pdf">Лицензия</a> · <a href="../dataset-provenance.json">Происхождение данных</a></p>'
    index = [note, '<p><a href="worst/index.html">Наибольшие ошибки относительно LaMa: три случая каждого выбранного checkpoint</a></p><ul>']
    pages, current, body, count = [], None, [], 0
    for case, source, holes in validation:
        if current != case["id"]:
            if current is not None:
                (directory / current / "index.html").write_text(page(current, ''.join(body) + footer), encoding="utf-8")
                pages.append({"path": current + "/index.html", "images": count})
            current, body, count = case["id"], [note], 0
            (directory / current).mkdir()
            index.append(f'<li><a href="{current}/index.html">{current}</a></li>')
        x, y = window(case["group_indices"][0])
        body.append(f'<h2 id="radius-{case["radius"]}">Радиус {case["radius"]} px</h2><div class="row detail">')
        for name, rgb, title in images(case, source, holes):
            filename = f'{case["radius"]}-{name}.png'
            Image.fromarray(rgb[y:y + 64, x:x + 64]).save(directory / current / filename)
            body.append(figure(filename, title))
            count += 1
        body.append('</div>')
    (directory / current / "index.html").write_text(page(current, ''.join(body) + footer), encoding="utf-8")
    pages.append({"path": current + "/index.html", "images": count})
    worst_folder = directory / "worst"
    worst_folder.mkdir()
    worst_body = [note, '<p>Случаи отсортированы после выбора checkpoint по наибольшему увеличению MAE относительно LaMa. '
                  'В каждом выбран компонент с наибольшим увеличением ошибки. Для этого обзора используется скрытый эталон; '
                  'это не алгоритм оценки уверенности при обработке фотографии. Список составлен после выбора checkpoint; '
                  'вся эта development-выборка ранее участвовала в выборе по средней ошибке.</p>']
    worst_records, count = [], 0
    cases_by_key = {(case["id"], case["radius"]): (case, source, holes) for case, source, holes in validation}
    for selection in report["selections"]:
        records = selected_records[selection["name"]]
        worst = sorted(records, key=lambda key: records[key]["metrics"]["missing_mae_rgb8"] - baseline_records[key]["metrics"]["missing_mae_rgb8"], reverse=True)[:3]
        for key in worst:
            case, source, holes = cases_by_key[key]
            items = images(case, source, holes)
            arrays = {name: rgb for name, rgb, _ in items}
            deltas = []
            for group_index in case["group_indices"]:
                group = manifest["groups"][group_index]
                x, y = group["origin_xy"]
                support = data[group["start"]][6] > 0
                errors = {name: float(np.abs(rgb[y:y + 48, x:x + 48].astype(np.int16) - source[y:y + 48, x:x + 48])[support].mean())
                          for name, rgb in arrays.items() if name in ("lama", selection["name"])}
                deltas.append(errors[selection["name"]] - errors["lama"])
            component = int(np.argmax(deltas))
            x, y = window(case["group_indices"][component])
            delta = records[key]["metrics"]["missing_mae_rgb8"] - baseline_records[key]["metrics"]["missing_mae_rgb8"]
            record = {"selection": selection["name"], "id": key[0], "radius": key[1], "component": component,
                      "case_mae_delta_rgb8": delta, "component_mae_delta_rgb8": deltas[component]}
            worst_records.append(record)
            worst_body.append(f'<h2>{selection["name"]} · {key[0]} · радиус {key[1]} · компонент {component + 1}</h2>'
                              f'<p>Увеличение MAE относительно LaMa: случай {delta:.3f}, показанный компонент {deltas[component]:.3f} RGB8.</p><div class="row detail">')
            for name, rgb, title in items:
                filename = f'{len(worst_records)}-{name}.png'
                Image.fromarray(rgb[y:y + 64, x:x + 64]).save(worst_folder / filename)
                worst_body.append(figure(filename, title))
                count += 1
            worst_body.append('</div>')
    (worst_folder / "index.html").write_text(page('Наибольшие ошибки восстановления относительно LaMa', ''.join(worst_body) + footer), encoding="utf-8")
    pages.append({"path": "worst/index.html", "images": count})
    index.append('</ul><p><a href="EasyPortrait-en.pdf">Лицензия данных</a> · <a href="dataset-provenance.json">Происхождение данных</a></p>')
    (directory / "index.html").write_text(page('Восстановление кожи: обучение на расширенном наборе', ''.join(index)), encoding="utf-8")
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
        for index, record in enumerate(pages):
            path = directory / record["path"]
            tab.goto(path.as_uri(), wait_until="load")
            images_ok = tab.locator("img").evaluate_all("nodes => nodes.map(n => n.complete && n.naturalWidth === 64)")
            assert len(images_ok) == record["images"] and all(images_ok)
            total += len(images_ok)
            for href in tab.locator("a").evaluate_all("nodes => nodes.map(n => n.getAttribute('href'))"):
                target = (path.parent / href).resolve()
                assert target.is_relative_to(directory) and target.is_file()
            if index == 0:
                tab.locator("h2").nth(0).evaluate("node => node.scrollIntoView({block:'start'})")
                tab.screenshot(path=str(directory / "first-small-mask.png"))
            if record["path"] == "worst/index.html":
                for section, title in ((0, "worst-first-control"), (len(worst_records) - 3, "worst-last-selection")):
                    tab.locator("h2").nth(section).evaluate("node => node.scrollIntoView({block:'start'})")
                    tab.screenshot(path=str(directory / (title + ".png")))
        browser.close()
    assert not errors and not remote
    result = {"pages_loaded": len(pages), "images_loaded": total, "verified_images_and_metrics": verified,
              "worst_cases": worst_records, "paired_subject_differences": paired_subjects,
              "paired_comparison_note": "Descriptive comparison only; both checkpoints were selected on this same development cohort.",
              "summary_sha256": digest(SUMMARY), "external_requests": remote,
              "javascript_errors": errors, "code_sha256": digest(ROOT / "scripts/review_dense_ranker.py"),
              "professional_quality_verified": False}
    (directory / "report.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    with (ROOT / "docs/results/dense-ranking-browser-v1.json").open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2)
    print(json.dumps(result))


if __name__ == "__main__":
    run()
