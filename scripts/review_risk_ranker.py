"""Check expected-regret adaptation and compare it with the matched full-candidate control."""
import argparse
import json
import os
import shutil
from urllib.parse import urlparse

import numpy as np
from PIL import Image
from playwright.sync_api import sync_playwright
import torch

from beautystudio.model_store import ROOT, digest
from scripts.diagnose_repair_transport import OUTPUT as DIAGNOSTIC
from scripts.evaluate_local_repair import BASELINE
from scripts.evaluate_repair_texture import equal_state, flat_cases
from scripts.review_local_repair import figure, page
from training.context_transport_ranker import from_state, initialize
from training.dense_transport import candidates
from training.local_repair import observations
from training.repair_transport import boundary_observations, compose
from training.train_risk_ranker import PLAN as TRAIN_PLAN, OUTPUT as TRAINING, PARENT, checked, load_cache, measure_dense
from training.train_local_repair import DATA
from training.train_transport_ranker import reconstruct
from training.transport_batching import choices_and_scores

PLAN = ROOT / "data/examples/native-risk-ranking-review-plan-v1.json"
OUTPUT = ROOT / ".artifacts/native-risk-ranking-review-v1"
SUMMARY = ROOT / "docs/results/risk-ranking-v1.json"
PARENT_IMAGES = ROOT / ".artifacts/native-dense-ranking-evaluation-v1/cost-002000/onnx-dml"
KNOWN_FAILURE = ("d88e1c52-3d6b-4514-8aa9-e9d18dc35858-0", 12, 1)


def prepare():
    plan, _ = checked(verify_cache=False)
    report = json.loads((TRAINING / "report.json").read_text(encoding="utf-8"))
    assert report["completed"] and report["full_batches_exact"] and report["reference_subset_batches_exact"] and report["group_and_augmentation_rngs_exact"] and report["identical_initial_predictions"]
    selections = []
    for variant in report["variants"]:
        steps = sorted({step for step in (variant["best_step"], variant["quality_selected_step"]) if step is not None})
        for step in steps:
            row = next(item for item in variant["history"] if item["step"] == step)
            selections.append({"name": f'{variant["name"]}-{step:06d}', "variant": variant["name"], "step": step,
                               "checkpoint": row["checkpoint"], "checkpoint_sha256": row["checkpoint_sha256"]})
    result = {"protocol": "native-risk-ranking-review-v1", "training_plan_sha256": digest(TRAIN_PLAN),
              "training_report_sha256": digest(TRAINING / "report.json"), "selections": selections,
              "gates": plan["gates"], "runtime_score_max_abs": .001,
              "known_failure": KNOWN_FAILURE, "review_rule": "All 192 cases scored; top three MAE regressions versus LaMa for each selected checkpoint, plus first small case and previously observed bright insertion. Visual review is post-selection on development data.",
              "export_policy": "No deployment export for a model failing quality gates. Passing models require separate CPU/DirectML export validation before any product integration.",
              "code_sha256": {name: digest(ROOT / name) for name in ("scripts/review_risk_ranker.py", "training/context_transport_ranker.py", "training/transport_batching.py")},
              "production_enabled": False, "professional_quality_verified": False}
    with PLAN.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2)
    print(json.dumps({"plan_sha256": digest(PLAN), "selections": selections}), flush=True)


def run():
    training_plan, manifest = checked(verify_cache=False)
    plan = json.loads(PLAN.read_text(encoding="utf-8"))
    assert digest(TRAIN_PLAN) == plan["training_plan_sha256"] and digest(TRAINING / "report.json") == plan["training_report_sha256"]
    for name, checksum in plan["code_sha256"].items():
        assert digest(ROOT / name) == checksum
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    trained = json.loads((TRAINING / "report.json").read_text(encoding="utf-8"))
    parent = torch.load(PARENT, map_location="cpu", weights_only=True)
    verified = 0
    for variant in trained["variants"]:
        for row in variant["history"]:
            assert digest(TRAINING / variant["name"] / row["checkpoint"]) == row["checkpoint_sha256"]
            verified += 1
        initial = torch.load(TRAINING / variant["name"] / "checkpoint-000000.pt", map_location="cpu", weights_only=True)
        model, optimizer = initialize(parent, variant["context"], "cpu", training_plan["new_branch_seed"])
        assert equal_state(initial["model"], model.state_dict()) and equal_state(initial["optimizer"], optimizer.state_dict())
        for key in ("numpy_rng", "torch_rng", "cuda_rng"):
            assert equal_state(parent[key], initial[key])
    assert trained["full_batches_exact"] and trained["reference_subset_batches_exact"] and trained["group_and_augmentation_rngs_exact"]
    assert trained["reference_sampling_sequence_verified"]
    assert all(row["reference_subset_exact"] and row["full_batch_exact"] for row in trained["variants"][0]["recorded_batches"])
    data, costs, feasible, validation = load_cache(manifest)
    baseline = json.loads((DIAGNOSTIC / "report.json").read_text(encoding="utf-8"))["baseline_radii"]
    baseline_rows = {(row["id"], row["radius"]): row for row in json.loads((BASELINE / "report.json").read_text(encoding="utf-8"))["rows"]}
    flat = json.loads((ROOT / "data/examples/native-transport-composition-plan-v1.json").read_text(encoding="utf-8"))["flat_controls"]
    OUTPUT.mkdir(exist_ok=False)
    report = {"completed": False, "plan_sha256": digest(PLAN), "verified_checkpoints": verified,
              "initial_model_optimizer_rngs_verified": True, "reference_subset_batches_exact": True, "full_batches_exact": True,
              "selections": [], "production_enabled": False, "professional_quality_verified": False,
              "new_directml_export_tested": False, "reserved_test_images_opened": False}
    try:
        for selection in plan["selections"]:
            state = torch.load(TRAINING / selection["variant"] / selection["checkpoint"], map_location="cpu", weights_only=True)
            model = from_state(state).eval()
            cpu_choices, cpu_scores = choices_and_scores(model, manifest, data, "cpu")
            model.cuda()
            choices, scores = choices_and_scores(model, manifest, data)
            delta = max(float(np.max(np.abs(np.asarray(scores[i]) - cpu_scores[i]))) for i in choices)
            changed = sum(choices[i] != cpu_choices[i] for i in choices)
            assert delta < plan["runtime_score_max_abs"] and changed == 0
            measured = measure_dense(choices, manifest, data, costs, feasible, validation, baseline, plan["gates"])
            reference = next(row for variant in trained["variants"] if variant["name"] == selection["variant"] for row in variant["history"] if row["step"] == selection["step"])["validation"]
            assert measured == reference
            result = {**selection, **measured, "cpu_cuda_max_score_difference": delta,
                      "changed_cpu_cuda_choices": changed, "group_scores": scores, "flat_controls": [],
                      "matched_control_validation": next(row["validation"] for row in trained["reused_control_history"] if row["step"] == selection["step"])}
            for row, (case, source, holes) in zip(result["rows"], validation):
                restored = reconstruct(source, case["group_indices"], choices, manifest["groups"], data)
                # Assemble again from observed features and verify the actual saved PNG.
                expected = source.copy()
                for index in case["group_indices"]:
                    group = manifest["groups"][index]
                    features = data[group["start"] + int(np.argmax(scores[index]))]
                    x, y = group["origin_xy"]
                    support = features[6] > 0
                    expected[y:y + 48, x:x + 48][support] = features[3:6].transpose(1, 2, 0)[support]
                path = OUTPUT / selection["name"] / case["id"] / f'{case["radius"]}.png'
                path.parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(restored).save(path)
                actual = np.asarray(Image.open(path).convert("RGB"))
                assert np.array_equal(actual, expected) and np.array_equal(actual[~holes], source[~holes])
                assert {**observations(source, actual, holes), **boundary_observations(source, actual, holes)} == row["metrics"]
                error = np.abs(actual.astype(np.int16) - source)[holes]
                row.update(result_sha256=digest(path), local_error={"maximum_channel_error_rgb8": int(error.max()), "p95_channel_error_rgb8": float(np.quantile(error, .95))})
            for identifier, colour, radius, source, holes in flat_cases(flat):
                groups = candidates(source, holes, np.ones(holes.shape, bool))
                with torch.inference_mode():
                    picked = [int(model(torch.from_numpy(g.inputs).to(device="cuda", dtype=torch.float32).div(255)).argmax()) for g in groups]
                assert np.array_equal(compose(source, groups, picked), source)
                result["flat_controls"].append({"id": identifier, "colour": colour, "radius": radius, "max_rgb8_difference": 0})
            report["selections"].append(result)
            (OUTPUT / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
            print(json.dumps({"selection": selection["name"], "mae_rgb8": measured["mean_missing_mae_rgb8"], "passed": measured["all_radius_gates_passed"], "cpu_cuda_delta": delta}), flush=True)
            model = None
            torch.cuda.empty_cache()
        report["review"] = gallery(report, manifest, data, validation, baseline_rows)
        report.update(completed=True, verified_images_and_metrics=len(report["selections"]) * len(validation))
        (OUTPUT / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        summary = json.loads(json.dumps(report))
        for selection in summary["selections"]:
            selection.pop("group_scores")
        with SUMMARY.open("x", encoding="utf-8") as stream:
            json.dump({**summary, "report_sha256": digest(OUTPUT / "report.json"), "training": trained}, stream, indent=2)
        print(json.dumps({"completed": True, "summary_sha256": digest(SUMMARY), "images": report["verified_images_and_metrics"]}), flush=True)
    except Exception as error:
        report["failure"] = {"type": type(error).__name__, "message": str(error)}
        (OUTPUT / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        raise


def gallery(report, manifest, data, validation, baseline_rows):
    records = {row["name"]: {(case["id"], case["radius"]): case for case in row["rows"]} for row in report["selections"]}
    previous = json.loads((PARENT_IMAGES.parents[1] / "report.json").read_text(encoding="utf-8"))
    selected_parent = next(row for row in previous["selections"] if row["variant"] == "cost" and row["step"] == 2000)
    parent_runtime = next(row for row in selected_parent["runtime"] if row["name"] == "onnx-dml")
    parent_rows = {(row["id"], row["radius"]): row for row in parent_runtime["rows"]}
    cases = {(case["id"], case["radius"]): (case, source, holes) for case, source, holes in validation}
    reviews = [{"reason": "first-small", "key": next(iter(cases)), "component": 0},
               {"reason": "known-bright-insertion", "key": KNOWN_FAILURE[:2], "component": KNOWN_FAILURE[2]}]
    for selection in report["selections"]:
        rows = records[selection["name"]]
        worst = sorted(rows, key=lambda key: rows[key]["metrics"]["missing_mae_rgb8"] - baseline_rows[key]["metrics"]["missing_mae_rgb8"], reverse=True)[:3]
        for key in worst:
            case, source, _ = cases[key]
            current = np.asarray(Image.open(OUTPUT / selection["name"] / key[0] / f'{key[1]}.png'))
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
            reviews.append({"reason": selection["name"] + "-worst", "key": key, "component": component,
                            "component_mae_delta_rgb8": deltas[component],
                            "case_mae_delta_rgb8": rows[key]["metrics"]["missing_mae_rgb8"] - baseline_rows[key]["metrics"]["missing_mae_rgb8"]})
    directory = OUTPUT / "gallery"
    directory.mkdir()
    shutil.copyfile(DATA / "EasyPortrait-en.pdf", directory / "EasyPortrait-en.pdf")
    (directory / "dataset-provenance.json").write_text(json.dumps(manifest["dataset"], indent=2), encoding="utf-8")
    body = ['<p class="note">EasyPortrait · Alexander Kapitanov, Karina Kvanchiani и участники. '
            'Синтетическое восстановление скрытых пикселей; та же development-выборка, использованная для выбора моделей. '
            'Это не проверка профессиональной Beauty-ретуши. Фрагменты 64×64 показаны без сглаживания. '
            '+0 означает исходные веса, если они оказались лучшими.</p><p><a href="EasyPortrait-en.pdf">Лицензия</a> · '
            '<a href="dataset-provenance.json">Происхождение данных</a></p>']
    count = 0
    for n, review in enumerate(reviews):
        key = review["key"]
        case, source, holes = cases[key]
        group = manifest["groups"][case["group_indices"][review["component"]]]
        ys, xs = np.nonzero(data[group["start"]][6])
        x = int(np.clip(group["origin_xy"][0] + (xs.min() + xs.max()) // 2 - 32, 0, 448))
        y = int(np.clip(group["origin_xy"][1] + (ys.min() + ys.max()) // 2 - 32, 0, 448))
        hidden = source.copy()
        hidden[holes] = 0
        items = [("original", source, "Исходные пиксели"), ("hidden", hidden, "Скрытый участок")]
        for name, path, title in (("lama", BASELINE / key[0] / f'{key[1]}.png', "LaMa"),
                                  ("parent", PARENT_IMAGES / key[0] / f'{key[1]}.png', "Исходная сеть · 13 000 шагов")):
            expected_sha = baseline_rows[key]["result_sha256"] if name == "lama" else parent_rows[key]["result_sha256"]
            assert digest(path) == expected_sha
            items.append((name, np.asarray(Image.open(path)), title))
        for selection in report["selections"]:
            path = OUTPUT / selection["name"] / key[0] / f'{key[1]}.png'
            assert digest(path) == records[selection["name"]][key]["result_sha256"]
            title = "Ожидаемая ошибка"
            items.append((selection["name"], np.asarray(Image.open(path)), f'{title} · +{selection["step"]}'))
            control_row = next(row for row in selection["matched_control_validation"]["rows"] if (row["id"], row["radius"]) == key)
            control_choices = dict(zip(case["group_indices"], control_row["choices"]))
            control_rgb = reconstruct(source, case["group_indices"], control_choices, manifest["groups"], data)
            assert {**observations(source, control_rgb, holes), **boundary_observations(source, control_rgb, holes)} == control_row["metrics"]
            items.append(("matched-control-" + selection["name"], control_rgb, f'Мягкая цель · тот же шаг +{selection["step"]}'))
        gx, gy = group["origin_xy"]
        support = data[group["start"]][6] > 0
        component_metrics = {}
        for name, rgb, _ in items:
            if name in ("original", "hidden"):
                continue
            difference = (rgb[gy:gy + 48, gx:gx + 48].astype(np.int16) - source[gy:gy + 48, gx:gx + 48])[support]
            component_metrics[name] = {"mae_rgb8": float(np.abs(difference).mean()),
                                       "signed_mean_rgb8": float(difference.mean()),
                                       "max_channel_error_rgb8": int(np.abs(difference).max())}
        review["component_metrics"] = component_metrics
        body.append(f'<h2>{review["reason"]} · радиус {key[1]} · компонент {review["component"] + 1}</h2><p>{key[0]}</p><div class="row detail">')
        for name, rgb, title in items:
            filename = f'{n}-{name}.png'
            Image.fromarray(rgb[y:y + 64, x:x + 64]).save(directory / filename)
            body.append(figure(filename, title))
            count += 1
        body.append('</div>')
    path = directory / "index.html"
    path.write_text(page("Heal: обучение по ожидаемой ошибке", ''.join(body)), encoding="utf-8")
    errors, remote = [], []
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
        tab.goto(path.as_uri(), wait_until="load")
        loaded = tab.locator("img").evaluate_all("nodes => nodes.map(n => n.complete && n.naturalWidth === 64)")
        assert len(loaded) == count and all(loaded)
        for href in tab.locator("a").evaluate_all("nodes => nodes.map(n => n.getAttribute('href'))"):
            target = (directory / href).resolve()
            assert target.is_relative_to(directory) and target.is_file()
        for index, name in ((1, "known-bright-insertion"), (2, "risk-worst")):
            tab.locator("h2").nth(index).evaluate("node => node.scrollIntoView({block:'start'})")
            tab.screenshot(path=str(directory / (name + ".png")))
        browser.close()
    assert not errors and not remote
    return {"cases": reviews, "images_loaded": count, "external_requests": remote, "javascript_errors": errors}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "run"))
    prepare() if parser.parse_args().action == "prepare" else run()
