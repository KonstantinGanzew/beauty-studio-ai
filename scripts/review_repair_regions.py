"""One local page showing all 192 context comparisons, with a browser asset check."""
import json
import shutil
from urllib.parse import urlparse

import numpy as np
from PIL import Image
from playwright.sync_api import sync_playwright

from beautystudio.model_store import ROOT, digest
from scripts.evaluate_local_repair import BASELINE, OUTPUT as GLOBAL, checked_evaluation
from scripts.evaluate_repair_regions import OUTPUT as LOCAL, PLAN
from scripts.review_local_repair import page, figure
from training.data import local_path, read_rgb
from training.train_local_repair import DATA


def build():
    _, manifest = checked_evaluation()
    report_path = ROOT / "docs/results/native-repair-regions-v1.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    parent = json.loads((ROOT / "docs/results/native-repair-v1.json").read_text(encoding="utf-8"))
    assert report["completed"] and report["plan_sha256"] == digest(PLAN)
    directory = ROOT / ".artifacts/native-repair-regions-review-v1"
    directory.mkdir(exist_ok=False)
    shutil.copyfile(DATA / "EasyPortrait-en.pdf", directory / "EasyPortrait-en.pdf")
    body = ['<p class="note">EasyPortrait · Alexander Kapitanov, Karina Kvanchiani и участники. Собственная публичная лицензия EasyPortrait. '
            'Исходные фрагменты и исследовательское восстановление случайно скрытых пикселей. '
            'Все 192 случая от 32 проверочных участников. Это не эталоны косметической ретуши. '
            'Новые веса не обучались: сравниваются окна 512 и 128 одной сети. Фрагменты 64×64 показаны в увеличении ×4.</p>']
    count = 0
    for row in manifest["samples"]:
        if row["split"] != "val":
            continue
        folder = directory / row["id"]
        folder.mkdir()
        source = read_rgb(local_path(DATA, row["target"]))
        for case in row["cases"]:
            radius = case["radius"]
            cx, cy = case["centers_xy"][0]
            x, y = int(np.clip(cx - 32, 0, 448)), int(np.clip(cy - 32, 0, 448))
            body.append(f'<h2>{row["id"]} · радиус {radius}</h2><div class="row detail">')
            items = [("original", source, "Исходные пиксели")]
            for name, path, title in (("lama", BASELINE, "LaMa · окно 512"), ("learned", GLOBAL, "Новая сеть · окно 512"), ("local", LOCAL, "Новая сеть · окно 128")):
                records = report["rows"] if name == "local" else parent["reports"][name]["rows"]
                record = next(item for item in records if (item["id"], item["radius"]) == (row["id"], radius))
                filename = path / row["id"] / f"{radius}.png"
                assert digest(filename) == record["result_sha256"]
                items.append((name, read_rgb(filename), title))
            for name, rgb, title in items:
                filename = f"{radius}-{name}.png"
                Image.fromarray(rgb[y:y + 64, x:x + 64]).save(folder / filename)
                body.append(figure(row["id"] + "/" + filename, title))
                count += 1
            body.append('</div>')
    assert count == 768
    body.append('<p><a href="EasyPortrait-en.pdf">Лицензия данных</a></p>')
    index = directory / "index.html"
    index.write_text(page('Проверка локального контекста восстановления', ''.join(body)), encoding="utf-8")
    remote, errors = [], []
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
        tab.goto(index.as_uri(), wait_until="load")
        images = tab.locator("img").evaluate_all("nodes => nodes.map(n => n.complete && n.naturalWidth === 64)")
        assert len(images) == 768 and all(images)
        for href in tab.locator("a").evaluate_all("nodes => nodes.map(n => n.getAttribute('href'))"):
            target = (directory / href).resolve()
            assert target.is_relative_to(directory) and target.is_file()
        tab.screenshot(path=str(directory / "first-comparisons.png"))
        tab.locator("h2").nth(2).evaluate("node => node.scrollIntoView({block:'start'})")
        tab.screenshot(path=str(directory / "first-large-mask.png"))
        browser.close()
    assert not remote and not errors
    result = {"pages_loaded": 1, "images_loaded": 768, "summary_sha256": digest(report_path),
              "code_sha256": digest(ROOT / "scripts/review_repair_regions.py"), "external_requests": remote,
              "javascript_errors": errors, "professional_quality_verified": False}
    (directory / "report.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    with (ROOT / "docs/results/native-repair-regions-browser-v1.json").open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2)
    print(json.dumps({"pages": 1, "images": 768}))


if __name__ == "__main__":
    build()
