"""Check facial context and reference type in existing local evaluation collections."""
import argparse
from collections import Counter
import json
import shutil
from urllib.parse import urlparse

from PIL import Image
from playwright.sync_api import sync_playwright

from beautystudio.faces import FaceEngine
from beautystudio.model_store import ROOT, digest, model_path
from training.data import local_path, read_rgb

PLAN = ROOT / "data/examples/mattifier-data-readiness-plan-v2.json"
OUTPUT = ROOT / ".artifacts/mattifier-data-readiness-v2"
SUMMARY = ROOT / "docs/results/mattifier-data-readiness-v2.json"
PAIRS = ROOT / "data/local/highlight-evaluation-v1"
PORTRAITS = ROOT / "data/local/photometric-portraits-v2"
CROPS = ROOT / "data/local/native-repair-v1"


def prepare():
    collections = [("paired", PAIRS), ("portrait", PORTRAITS), ("crop", CROPS)]
    records, manifests = [], {}
    for kind, folder in collections:
        path = folder / "manifest.json"
        manifest = json.loads(path.read_text(encoding="utf-8"))
        manifests[str(path.relative_to(ROOT)).replace("\\", "/")] = digest(path)
        for sample in manifest["samples"]:
            if kind != "paired" and sample["split"] != "val":
                continue
            if kind == "paired":
                for role in ("input", "target"):
                    member = sample["members"][role]
                    records.append({"kind": kind, "id": sample["id"], "role": role,
                                    "source_subset": sample["source_subset"], "image": str(local_path(folder, member["file"]).relative_to(ROOT)).replace("\\", "/"),
                                    "sha256": member["sha256"], "reference_type": "Published general-object specular/diffuse pair; facial applicability unverified."})
            else:
                field = "image" if kind == "portrait" else "target"
                records.append({"kind": kind, "id": sample["id"], "role": "original", "subject_id": sample["subject_id"],
                                "source_id": sample.get("source_id", sample["id"]), "split": "val",
                                "image": str(local_path(folder, sample[field]).relative_to(ROOT)).replace("\\", "/"),
                                "sha256": sample[field + "_sha256"],
                                "reference_type": "Unretouched original; no isolated diffuse or professional Mattifier reference."})
    assert Counter(row["kind"] for row in records) == {"paired": 24, "portrait": 32, "crop": 64}
    assert len({row["subject_id"] for row in records if row["kind"] == "portrait"}) == 32
    result = {"protocol": "mattifier-data-readiness-v2", "manifest_sha256": manifests, "records": records,
              "face_model_sha256": digest(model_path("face_landmarks")),
              "code_sha256": {name: digest(ROOT / name) for name in ("scripts/audit_mattifier_data_readiness.py", "beautystudio/faces.py")},
              "interpretation": "Face detection checks available facial context only. A missing detection is not proof of no face; a detection is not proof of skin/gloss labels or an acceptable target. Inspect all 12 paired scenes visually. All EasyPortrait inputs are from the existing development partition.",
              "reserved_test_images_opened": False, "training_performed": False, "production_enabled": False}
    with PLAN.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2)
    print(json.dumps({"plan_sha256": digest(PLAN), "records": len(records)}), flush=True)


def run():
    plan = json.loads(PLAN.read_text(encoding="utf-8"))
    for group in ("manifest_sha256", "code_sha256"):
        for path, checksum in plan[group].items():
            assert digest(ROOT / path) == checksum
    assert digest(model_path("face_landmarks")) == plan["face_model_sha256"]
    OUTPUT.mkdir(exist_ok=False)
    engine, rows = FaceEngine(), []
    try:
        for index, record in enumerate(plan["records"]):
            path = local_path(ROOT, record["image"])
            assert digest(path) == record["sha256"]
            rgb = read_rgb(path)
            height, width = rgb.shape[:2]
            faces = engine.landmarks(rgb)
            bounds = []
            for face in faces:
                pixels = face[:, :2] * [width, height]
                low, high = pixels.min(0), pixels.max(0)
                bounds.append({"xyxy": [float(value) for value in (*low, *high)],
                               "width": float(high[0] - low[0]), "height": float(high[1] - low[1]),
                               "all_landmarks_inside_image": bool((face[:, :2] >= 0).all() and (face[:, :2] <= 1).all())})
            preview = Image.fromarray(rgb)
            preview.thumbnail((280, 180), Image.Resampling.LANCZOS)
            filename = f"{index:03d}.png"
            preview.save(OUTPUT / filename)
            rows.append({**record, "width": width, "height": height, "faces": len(faces), "bounds": bounds,
                         "search_windows": engine.search_windows, "search_limited": engine.search_limited,
                         "preview": filename, "preview_sha256": digest(OUTPUT / filename)})
            assert digest(path) == record["sha256"]
    finally:
        engine.close()
    counts = {}
    for kind in ("paired", "portrait", "crop"):
        subset = [row for row in rows if row["kind"] == kind]
        counts[kind] = {"images": len(subset), "images_with_detected_face": sum(row["faces"] > 0 for row in subset),
                        "images_without_detected_face": sum(row["faces"] == 0 for row in subset),
                        "reference_type": subset[0]["reference_type"]}
    shutil.copyfile(CROPS / "EasyPortrait-en.pdf", OUTPUT / "EasyPortrait-en.pdf")
    shutil.copyfile(ROOT / ".artifacts/highlight-native-audit-v1/ATTRIBUTION.txt", OUTPUT / "highlight-ATTRIBUTION.txt")
    (OUTPUT / "dataset-provenance.json").write_text(json.dumps({"paired": json.loads((PAIRS / "manifest.json").read_text(encoding="utf-8")),
                                                               "portrait": json.loads((PORTRAITS / "manifest.json").read_text(encoding="utf-8"))["dataset"]}, indent=2), encoding="utf-8")
    browser = gallery(rows)
    report = {"completed": True, "plan_sha256": digest(PLAN), "counts": counts, "rows": rows, "browser": browser,
              "reserved_test_images_opened": False, "training_performed": False, "new_model_inference": "Existing FaceEngine only; no Mattifier output or quality claim.",
              "professional_mattifier_quality_verified": False, "production_enabled": False}
    with SUMMARY.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2)
    print(json.dumps({"completed": True, "counts": counts, "summary_sha256": digest(SUMMARY)}), flush=True)


def gallery(rows):
    body = ['<!doctype html><html lang="ru"><meta charset="utf-8"><meta http-equiv="Content-Security-Policy" content="default-src \'none\'; img-src \'self\'; style-src \'unsafe-inline\'">',
            '<title>Mattifier: пригодность имеющихся данных</title><style>body{background:#171b20;color:#eee;font:15px/1.5 system-ui;margin:24px}a{color:#8ed1fc}.grid{display:grid;grid-template-columns:repeat(3,1fr);gap:16px}.pair{display:flex;gap:8px}article{padding:10px;background:#242a32}img{max-width:100%;height:150px;object-fit:contain}.pair div{width:50%}h2{margin-top:30px}small{overflow-wrap:anywhere;display:block}</style>',
            '<h1>Mattifier: проверка контекста и эталонов</h1><p>Обнаружение лица не подтверждает наличие правильной маски кожи или эталона матирования. Отсутствие обнаружения не доказывает отсутствия лица. Превью уменьшены только для просмотра; исходники не изменены.</p>',
            '<p>EasyPortrait: Alexander Kapitanov, Karina Kvanchiani и участники. <a href="EasyPortrait-en.pdf">Лицензия</a> · <a href="highlight-ATTRIBUTION.txt">Источники Dehighlight</a> · <a href="dataset-provenance.json">Происхождение данных</a></p>',
            '<h2>Все 12 опубликованных пар</h2><div class="grid" id="paired">']
    pairs = [row for row in rows if row["kind"] == "paired"]
    for a, b in zip(pairs[::2], pairs[1::2]):
        assert a["id"] == b["id"]
        body.append(f'<article><b>{a["id"]} · {a["source_subset"]}</b><div class="pair">')
        for row in (a, b):
            body.append(f'<div><img src="{row["preview"]}" alt="{row["role"]}"><small>{row["role"]} · {row["width"]}×{row["height"]} · лиц: {row["faces"]}</small></div>')
        body.append('</div></article>')
    body.append('</div>')
    for kind, title in (("portrait", "Исходные портреты: нет эталона матирования"), ("crop", "Участки для восстановления: нет эталона матирования")):
        body.append(f'<h2>{title}</h2><div class="grid" id="{kind}">')
        for row in rows:
            if row["kind"] == kind:
                body.append(f'<article><img src="{row["preview"]}" alt="{kind}"><small>{row["id"]} · лиц: {row["faces"]} · {row["width"]}×{row["height"]}</small></article>')
        body.append('</div>')
    path = OUTPUT / "index.html"
    path.write_text(''.join(body) + '</html>', encoding="utf-8")
    errors, remote = [], []
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(channel="msedge", headless=True)
        tab = browser.new_page(viewport={"width": 1300, "height": 1200})
        tab.on("pageerror", lambda error: errors.append(str(error)))
        def intercept(route):
            if urlparse(route.request.url).scheme in ("http", "https"):
                remote.append(urlparse(route.request.url).netloc)
                route.abort()
            else:
                route.continue_()
        tab.route("**/*", intercept)
        tab.goto(path.as_uri(), wait_until="load")
        loaded = tab.locator("img").evaluate_all("nodes => nodes.map(n => n.complete && n.naturalWidth > 0)")
        assert len(loaded) == len(rows) and all(loaded)
        for href in tab.locator("a").evaluate_all("nodes => nodes.map(n => n.getAttribute('href'))"):
            target = (OUTPUT / href).resolve()
            assert target.is_relative_to(OUTPUT) and target.is_file()
        tab.locator("#paired").screenshot(path=str(OUTPUT / "all-pairs.png"))
        tab.locator("#crop").evaluate("node => node.scrollIntoView({block:'start'})")
        tab.screenshot(path=str(OUTPUT / "crop-context.png"))
        browser.close()
    assert not errors and not remote
    return {"images_loaded": len(rows), "external_requests": remote, "javascript_errors": errors}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "run"))
    prepare() if parser.parse_args().action == "prepare" else run()
