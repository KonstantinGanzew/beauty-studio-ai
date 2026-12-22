"""Independently reconstruct frozen orientation-mean results and review fixed cases."""
import argparse
import json
import shutil
from urllib.parse import urlparse

import numpy as np
from PIL import Image
from playwright.sync_api import sync_playwright

from beautystudio.model_store import ROOT, digest
from scripts.diagnose_donor_symmetry import checked, PLAN as DIAGNOSTIC_PLAN, OUTPUT as DIAGNOSTIC
from scripts.diagnose_repair_transport import OUTPUT as BASELINE_METRICS
from scripts.evaluate_local_repair import BASELINE
from scripts.review_local_repair import figure, page
from training.local_repair import observations
from training.repair_transport import boundary_observations
from training.train_local_repair import DATA
from training.train_risk_ranker import load_cache, measure_dense

PLAN = ROOT / "data/examples/native-donor-symmetry-review-plan-v1.json"
OUTPUT = DIAGNOSTIC / "review"
SUMMARY = ROOT / "docs/results/donor-symmetry-review-v1.json"
KNOWN_FAILURE = ("d88e1c52-3d6b-4514-8aa9-e9d18dc35858-0", 12, 1)


def prepare():
    checked()
    plan = {"protocol": "native-donor-symmetry-review-v1", "diagnostic_plan_sha256": digest(DIAGNOSTIC_PLAN),
            "code_sha256": digest(ROOT / "scripts/review_donor_symmetry.py"),
            "verification": "All scores, choices, 576 saved images, outside pixels and metrics; independently assemble pixels from selected candidate channels and recompute float64 sum/8.",
            "visual_rule": "First small case, known bright insertion, top three orbit-mean MAE regressions against LaMa per model. Compare source, hidden, LaMa and identity/mean for all three models. No outcome-based model selection.",
            "known_failure": KNOWN_FAILURE, "production_enabled": False, "professional_quality_verified": False}
    with PLAN.open("x", encoding="utf-8") as stream:
        json.dump(plan, stream, indent=2)
    print(json.dumps({"plan_sha256": digest(PLAN)}), flush=True)


def assemble(source, case, choices, manifest, data):
    output = source.copy()
    for index in case["group_indices"]:
        group = manifest["groups"][index]
        value = data[group["start"] + choices[index]]
        support = value[6] > 0
        x, y = group["origin_xy"]
        output[y:y + 48, x:x + 48][support] = np.moveaxis(value[3:6], 0, -1)[support]
    return output


def run():
    diagnostic_plan, manifest = checked()
    plan = json.loads(PLAN.read_text(encoding="utf-8"))
    assert digest(DIAGNOSTIC_PLAN) == plan["diagnostic_plan_sha256"]
    assert digest(ROOT / "scripts/review_donor_symmetry.py") == plan["code_sha256"]
    report_path = DIAGNOSTIC / "report.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["completed"] and report["plan_sha256"] == digest(DIAGNOSTIC_PLAN)
    data, costs, feasible, validation = load_cache(manifest)
    baseline = json.loads((BASELINE_METRICS / "report.json").read_text(encoding="utf-8"))["baseline_radii"]
    baseline_rows = {(row["id"], row["radius"]): row for row in json.loads((BASELINE / "report.json").read_text(encoding="utf-8"))["rows"]}
    first = next(group["start"] for group in manifest["groups"] if group["split"] == "val")
    choices, verified = {}, 0
    for model in report["models"]:
        path = DIAGNOSTIC / (model["name"] + "-scores.npy")
        assert digest(path) == model["scores_sha256"]
        scores = np.load(path, allow_pickle=False)
        assert scores.shape == (report["validation_candidates"], 8) and np.isfinite(scores).all()
        identity, mean = {}, {}
        for row in model["group_diagnostics"]:
            index = row["index"]
            group = manifest["groups"][index]
            a, b = group["start"] - first, group["start"] + group["count"] - first
            picked = np.argmax(scores[a:b], axis=0)
            identity[index] = int(picked[0])
            mean[index] = int(np.argmax(np.sum(scores[a:b], axis=1, dtype=np.float64) / 8))
            assert picked.tolist() == row["orientation_choices"] and mean[index] == row["mean_choice"]
            features = data[group["start"] + np.r_[picked, mean[index]]]
            support = features[0, 6] > 0
            rgb = features[:, 3:6][:, :, support]
            same = np.all(rgb == rgb[:1], axis=(1, 2))
            assert same[:8].tolist() == row["orientation_same_rgb_as_identity"]
            assert bool(same[8]) == row["mean_same_rgb_as_identity"]
            target_costs = costs[group["start"]:group["start"] + group["count"]].astype(np.float64)
            assert (target_costs[picked] - target_costs.min()).tolist() == row["orientation_cost_regret_rgb8"]
            assert feasible[group["start"] + picked].tolist() == row["orientation_texture_feasible"]
        choices[model["name"]] = {"identity": identity, "mean": mean}
        for mode, selected in (("identity", identity), ("mean", mean)):
            actual = measure_dense(selected, manifest, data, costs, feasible, validation, baseline, diagnostic_plan["gates"])
            expected = json.loads(json.dumps(model[mode + "_validation"]))
            for row in expected["rows"]:
                row.pop("result_sha256", None)
            assert actual == expected
        rows = {(row["id"], row["radius"]): row for row in model["mean_validation"]["rows"]}
        for case, source, holes in validation:
            row = rows[(case["id"], case["radius"])]
            path = DIAGNOSTIC / model["name"] / case["id"] / f'{case["radius"]}.png'
            assert digest(path) == row["result_sha256"]
            actual = np.asarray(Image.open(path).convert("RGB"))
            assert np.array_equal(actual, assemble(source, case, mean, manifest, data))
            assert np.array_equal(actual[~holes], source[~holes])
            assert {**observations(source, actual, holes), **boundary_observations(source, actual, holes)} == row["metrics"]
            verified += 1
    OUTPUT.mkdir(exist_ok=False)
    review = gallery(report, manifest, data, validation, baseline_rows, choices)
    result = {"completed": True, "plan_sha256": digest(PLAN), "diagnostic_report_sha256": digest(report_path),
              "verified_images_and_metrics": verified, "verified_group_scores": sum(len(model["group_diagnostics"]) for model in report["models"]),
              "gallery": review, "production_enabled": False, "professional_quality_verified": False,
              "new_directml_export_tested": False, "reserved_test_images_opened": False}
    with SUMMARY.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2)
    print(json.dumps({"completed": True, "verified_images": verified, "summary_sha256": digest(SUMMARY)}), flush=True)


def gallery(report, manifest, data, validation, baseline_rows, choices):
    cases = {(case["id"], case["radius"]): (case, source, holes) for case, source, holes in validation}
    reviews = [{"reason": "first-small", "key": next(iter(cases)), "component": 0},
               {"reason": "known-bright-insertion", "key": KNOWN_FAILURE[:2], "component": KNOWN_FAILURE[2]}]
    for model in report["models"]:
        worst = sorted(model["mean_validation"]["rows"], key=lambda row: row["metrics"]["missing_mae_rgb8"] - baseline_rows[(row["id"], row["radius"])]["metrics"]["missing_mae_rgb8"], reverse=True)[:3]
        for row in worst:
            key = row["id"], row["radius"]
            case, source, _ = cases[key]
            current = assemble(source, case, choices[model["name"]]["mean"], manifest, data)
            base_path = BASELINE / key[0] / f'{key[1]}.png'
            assert digest(base_path) == baseline_rows[key]["result_sha256"]
            base = np.asarray(Image.open(base_path))
            deltas = []
            for index in case["group_indices"]:
                group = manifest["groups"][index]
                x, y = group["origin_xy"]
                support = data[group["start"]][6] > 0
                errors = [float(np.abs(rgb[y:y + 48, x:x + 48].astype(np.int16) - source[y:y + 48, x:x + 48])[support].mean()) for rgb in (current, base)]
                deltas.append(errors[0] - errors[1])
            component = int(np.argmax(deltas))
            reviews.append({"reason": model["name"] + "-worst", "key": key, "component": component,
                            "component_mae_delta_rgb8": deltas[component],
                            "case_mae_delta_rgb8": row["metrics"]["missing_mae_rgb8"] - baseline_rows[key]["metrics"]["missing_mae_rgb8"]})
    shutil.copyfile(DATA / "EasyPortrait-en.pdf", OUTPUT / "EasyPortrait-en.pdf")
    (OUTPUT / "dataset-provenance.json").write_text(json.dumps(manifest["dataset"], indent=2), encoding="utf-8")
    body = ['<p>EasyPortrait · Alexander Kapitanov, Karina Kvanchiani и участники. Синтетически скрытые пиксели; повторно используемая development-выборка. '
            'Это не проверка профессиональной Beauty-ретуши. Среднее восьми оценок выбирает один исходный фрагмент; RGB не усредняются. '
            'Фрагменты 64×64 показаны без сглаживания.</p><p><a href="EasyPortrait-en.pdf">Лицензия</a> · <a href="dataset-provenance.json">Происхождение данных</a></p>']
    count = 0
    for n, review in enumerate(reviews):
        key = review["key"]
        case, source, holes = cases[key]
        group = manifest["groups"][case["group_indices"][review["component"]]]
        support = data[group["start"]][6] > 0
        ys, xs = np.nonzero(support)
        gx, gy = group["origin_xy"]
        x = int(np.clip(gx + (xs.min() + xs.max()) // 2 - 32, 0, 448))
        y = int(np.clip(gy + (ys.min() + ys.max()) // 2 - 32, 0, 448))
        hidden = source.copy()
        hidden[holes] = 0
        base_path = BASELINE / key[0] / f'{key[1]}.png'
        assert digest(base_path) == baseline_rows[key]["result_sha256"]
        items = [("original", source, "Исходные пиксели"), ("hidden", hidden, "Скрытый участок"), ("lama", np.asarray(Image.open(base_path)), "LaMa")]
        for model in report["models"]:
            for mode in ("identity", "mean"):
                rgb = assemble(source, case, choices[model["name"]][mode], manifest, data)
                title = model["name"] + (" · исходная ориентация" if mode == "identity" else " · среднее 8 оценок")
                items.append((model["name"] + "-" + mode, rgb, title))
        review["component_metrics"] = {}
        body.append(f'<h2>{review["reason"]} · радиус {key[1]} · компонент {review["component"] + 1}</h2><p>{key[0]}</p><div class="row detail">')
        for name, rgb, title in items:
            filename = f'{n}-{name}.png'
            Image.fromarray(rgb[y:y + 64, x:x + 64]).save(OUTPUT / filename)
            body.append(figure(filename, title))
            count += 1
            if name not in ("original", "hidden"):
                error = (rgb[gy:gy + 48, gx:gx + 48].astype(np.int16) - source[gy:gy + 48, gx:gx + 48])[support]
                review["component_metrics"][name] = {"mae_rgb8": float(np.abs(error).mean()), "signed_mean_rgb8": float(error.mean()), "max_channel_error_rgb8": int(np.abs(error).max())}
        body.append('</div>')
    path = OUTPUT / "index.html"
    path.write_text(page("Heal: устойчивость к ориентации", ''.join(body)), encoding="utf-8")
    errors, remote = [], []
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(channel="msedge", headless=True)
        tab = browser.new_page(viewport={"width": 1300, "height": 1500})
        tab.on("pageerror", lambda error: errors.append(str(error)))
        def intercept(route):
            if urlparse(route.request.url).scheme in ("http", "https"):
                remote.append(urlparse(route.request.url).netloc)
                route.abort()
            else:
                route.continue_()
        tab.route("**/*", intercept)
        tab.goto(path.as_uri(), wait_until="load")
        loaded = tab.locator("img").evaluate_all("nodes => nodes.map(n => n.complete && n.naturalWidth === 64)")
        assert len(loaded) == count and all(loaded)
        for href in tab.locator("a").evaluate_all("nodes => nodes.map(n => n.getAttribute('href'))"):
            target = (OUTPUT / href).resolve()
            assert target.is_relative_to(OUTPUT) and target.is_file()
        for index, name in ((1, "known-bright-insertion"), (2, "parent-worst"), (5, "soft-full-worst"), (8, "risk-worst")):
            tab.locator("h2").nth(index).evaluate("node => node.scrollIntoView({block:'start'})")
            tab.screenshot(path=str(OUTPUT / (name + ".png")))
        browser.close()
    assert not errors and not remote
    return {"cases": reviews, "images_loaded": count, "external_requests": remote, "javascript_errors": errors}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "run"))
    prepare() if parser.parse_args().action == "prepare" else run()
