"""Verify native outputs and display every validation case with explicit oracle labels."""
import json
import shutil
from urllib.parse import urlparse

import numpy as np
from PIL import Image
from playwright.sync_api import sync_playwright

from beautystudio.model_store import ROOT, digest
from scripts.diagnose_repair_transport import OUTPUT as DIRECT
from scripts.diagnose_transport_composition import OUTPUT as FITTED
from scripts.evaluate_local_repair import BASELINE
from scripts.evaluate_transport_ranker_v2 import OUTPUT, SUMMARY, checked
from scripts.review_local_repair import figure, page
from training.local_repair import observations
from training.repair_transport import boundary_observations
from training.train_local_repair import DATA
from training.train_transport_ranker import load_cache


def run():
    plan, _, manifest = checked()
    report = json.loads(SUMMARY.read_text(encoding="utf-8"))
    assert report["completed"] and digest(OUTPUT / "report.json") == report["report_sha256"]
    data, _, validation = load_cache(manifest)
    directory = ROOT / ".artifacts/native-transport-ranking-review-v1"
    directory.mkdir(exist_ok=False)
    shutil.copyfile(DATA / "EasyPortrait-en.pdf", directory / "EasyPortrait-en.pdf")
    (directory / "dataset-provenance.json").write_text(json.dumps(manifest["dataset"], indent=2), encoding="utf-8")
    verified = 0
    indexed = {}
    for runtime in report["runtime"]:
        records = {(row["id"], row["radius"]): row for row in runtime["rows"]}
        indexed[runtime["name"]] = records
        for case, source, holes in validation:
            record = records[(case["id"], case["radius"])]
            result_path = OUTPUT / runtime["name"] / case["id"] / f'{case["radius"]}.png'
            assert digest(result_path) == record["result_sha256"]
            result = np.asarray(Image.open(result_path).convert("RGB"))
            expected = source.copy()
            for index, choice in zip(case["group_indices"], record["choices"]):
                group = manifest["groups"][index]
                values = runtime["group_scores"][str(index)]
                assert choice == int(np.argmax(values)) and len(values) == group["count"]
                features = data[group["start"] + choice]
                x, y = group["origin_xy"]
                support = features[6] > 0
                expected[y:y + 48, x:x + 48][support] = features[3:6].transpose(1, 2, 0)[support]
            assert np.array_equal(expected, result)
            measured = {**observations(source, result, holes), **boundary_observations(source, result, holes)}
            assert measured == record["metrics"] and measured["outside_max_rgb8"] == 0
            verified += 1
    assert verified == 576
    prior_reports = {"direct": json.loads((DIRECT / "report.json").read_text(encoding="utf-8")),
                     "fitted": json.loads((FITTED / "report.json").read_text(encoding="utf-8")),
                     "lama": json.loads((BASELINE / "report.json").read_text(encoding="utf-8"))}
    prior = {name: {(row["id"], row["radius"], row.get("mode")): row for row in report["rows"]} for name, report in prior_reports.items()}
    note = ('<p class="note">EasyPortrait · Alexander Kapitanov, Karina Kvanchiani и участники. Собственная публичная лицензия EasyPortrait. '
            'Все 192 ранее использованные проверочные маски, 64 фрагмента от 32 участников. '
            'Восстановление исходных пикселей не является эталонной косметической ретушью. '
            'Показан первый из трёх скрытых участков каждой маски, 64×64 пикселя с увеличением ×4. '
            'Нейросеть выбирает наблюдаемый фрагмент кожи; согласование границы выполняется обычным решением уравнения Дирихле. '
            '<strong>Два столбца «ЭТАЛОН» используют скрытые оригинальные пиксели для выбора и недоступны при обычной обработке.</strong> '
            'Они показаны только как диагностика. Экспертной аттестации Beauty/Fashion нет.</p>')
    footer = '<p><a href="../index.html">Все фрагменты</a> · <a href="../EasyPortrait-en.pdf">Лицензия</a> · <a href="../dataset-provenance.json">Происхождение данных</a></p>'
    index = [note, f'<p>Выбрана нейросеть после {plan["selected_step"]} шагов по минимальной ошибке на этой development-выборке.</p><ul>']
    pages, current, body, count = [], None, [], 0
    for case, source, holes in validation:
        if current != case["id"]:
            if current is not None:
                (directory / current / "index.html").write_text(page(current, ''.join(body) + footer), encoding="utf-8")
                pages.append({"path": current + "/index.html", "images": count})
            current, body, count = case["id"], [note], 0
            (directory / current).mkdir()
            index.append(f'<li><a href="{current}/index.html">{current}</a></li>')
        radius = case["radius"]
        hidden = source.copy()
        hidden[holes] = 0
        items = [("original", source, "Исходные пиксели"), ("hidden", hidden, "Скрытый участок")]
        for name, folder, mode, title in (("lama", BASELINE, None, "LaMa"), ("direct", DIRECT, "boundary", "Прямой перенос · подбор по границе"),
                                         ("fitted", FITTED, "boundary", "Согласование границы · без обучения"),
                                         ("fitted", FITTED, "target-cost", "ЭТАЛОН · выбор по скрытой ошибке"),
                                         ("fitted", FITTED, "target-texture-constrained", "ЭТАЛОН · ограничение текстуры")):
            path = (folder / current / f"{radius}.png") if mode is None else (folder / mode / current / f"{radius}.png")
            assert digest(path) == prior[name][(current, radius, mode)]["result_sha256"]
            items.append((name + (mode or ""), np.asarray(Image.open(path).convert("RGB")), title))
        learned_path = OUTPUT / "onnx-dml" / current / f"{radius}.png"
        assert digest(learned_path) == indexed["onnx-dml"][(current, radius)]["result_sha256"]
        items.insert(5, ("learned", np.asarray(Image.open(learned_path).convert("RGB")), "Обученная сеть выбора · DirectML"))
        first = manifest["groups"][case["group_indices"][0]]
        features = data[first["start"]]
        ys, xs = np.nonzero(features[6])
        cx, cy = first["origin_xy"][0] + (xs.min() + xs.max()) // 2, first["origin_xy"][1] + (ys.min() + ys.max()) // 2
        x, y = int(np.clip(cx - 32, 0, 448)), int(np.clip(cy - 32, 0, 448))
        body.append(f'<h2>Радиус {radius} px</h2><div class="row detail">')
        for name, rgb, title in items:
            filename = f"{radius}-{name}.png"
            Image.fromarray(rgb[y:y + 64, x:x + 64]).save(directory / current / filename)
            body.append(figure(filename, title))
            count += 1
        body.append('</div>')
    (directory / current / "index.html").write_text(page(current, ''.join(body) + footer), encoding="utf-8")
    pages.append({"path": current + "/index.html", "images": count})
    index.append('</ul><p><a href="EasyPortrait-en.pdf">Лицензия данных</a> · <a href="dataset-provenance.json">Происхождение данных</a></p>')
    (directory / "index.html").write_text(page('Перенос текстуры: обучение выбора фрагмента', ''.join(index)), encoding="utf-8")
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
                for position, title in ((0, "first-small-mask"), (2, "first-large-mask")):
                    tab.locator("h2").nth(position).evaluate("node => node.scrollIntoView({block:'start'})")
                    tab.screenshot(path=str(directory / (title + ".png")))
        browser.close()
    assert not errors and not remote and total == 1536
    result = {"pages_loaded": len(pages), "images_loaded": total, "verified_neural_compositions_and_metrics": verified,
              "summary_sha256": digest(SUMMARY), "external_requests": remote, "javascript_errors": errors,
              "code_sha256": digest(ROOT / "scripts/review_transport_ranker.py"), "professional_quality_verified": False}
    (directory / "report.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    with (ROOT / "docs/results/transport-ranking-browser-v1.json").open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2)
    print(json.dumps(result))


if __name__ == "__main__":
    run()
