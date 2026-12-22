"""Verify ranking diagnostics, CPU probes and fixed training/development detail cases."""
import argparse
import json
import shutil
from urllib.parse import urlparse

import numpy as np
from PIL import Image
from playwright.sync_api import sync_playwright
import torch

from beautystudio.model_store import ROOT, digest
from scripts.diagnose_ranking_fit import checked, PLAN as FIT_PLAN, OUTPUT as FIT, SUMMARY as FIT_SUMMARY
from scripts.prepare_compact_donors import OUTPUT as COMPACT
from scripts.prepare_dense_training import OUTPUT as CACHE
from scripts.review_local_repair import figure, page
from training.compact_donors import CompactDonors
from training.context_transport_ranker import from_state
from training.data import local_path, read_rgb
from training.dense_ranking import sample_candidates
from training.local_repair import observations
from training.ranking_diagnostics import aggregate, ranking_statistics
from training.repair_transport import DonorGroup, target_costs
from training.train_local_repair import DATA
from training.train_transport_ranker import reconstruct

PLAN = ROOT / "data/examples/native-ranking-fit-review-plan-v1.json"
OUTPUT = FIT / "review"
SUMMARY = ROOT / "docs/results/ranking-fit-review-v1.json"


def prepare():
    _, manifest = checked()
    report = json.loads(FIT_SUMMARY.read_text(encoding="utf-8"))
    assert report["completed"] and digest(FIT / "report.json") == report["report_sha256"]
    context = next(row for row in report["models"] if row["name"] == "context-16000")
    path = FIT / "context-16000-groups.json"
    assert digest(path) == context["groups_sha256"]
    rows = json.loads(path.read_text(encoding="utf-8"))
    cases = [{"reason": "train-worst-radius-" + str(radius), "group_index": max((row for row in rows if row["split"] == "train" and row["radius"] == radius), key=lambda row: row["full"]["cost_regret_rgb8"])["index"]} for radius in (3, 6, 12)]
    known = next(i for i, g in enumerate(manifest["groups"]) if g["id"] == "d88e1c52-3d6b-4514-8aa9-e9d18dc35858-0" and g["radius"] == 12 and g["component"] == 1)
    cases.append({"reason": "known-validation-bright-insertion", "group_index": known})
    probes = []
    for split in ("train", "val"):
        for radius in (3, 6, 12):
            indices = [i for i, g in enumerate(manifest["groups"]) if g["split"] == split and g["radius"] == radius]
            probes.extend([indices[0], indices[-1]])
    result = {"protocol": "native-ranking-fit-review-v1", "fit_plan_sha256": digest(FIT_PLAN), "fit_summary_sha256": digest(FIT_SUMMARY),
              "cases": cases, "cpu_probe_groups": probes, "runtime_score_max_abs": .001,
              "code_sha256": digest(ROOT / "scripts/review_ranking_fit.py"),
              "scope": "Recompute saved statistics from stored scores; 12 CPU groups per frozen model; all candidates of four visual groups independently checked against hidden source RGB labels. No new training or model selection.",
              "production_enabled": False, "professional_quality_verified": False}
    with PLAN.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2)
    print(json.dumps({"plan_sha256": digest(PLAN), "cases": cases}), flush=True)


def run():
    fit_plan, manifest = checked()
    plan = json.loads(PLAN.read_text(encoding="utf-8"))
    assert digest(FIT_PLAN) == plan["fit_plan_sha256"] and digest(FIT_SUMMARY) == plan["fit_summary_sha256"]
    assert digest(ROOT / "scripts/review_ranking_fit.py") == plan["code_sha256"]
    fit = json.loads(FIT_SUMMARY.read_text(encoding="utf-8"))
    data = CompactDonors(COMPACT)
    costs = np.load(CACHE / "costs.npy", allow_pickle=False)
    feasible = np.load(CACHE / "texture.npy", allow_pickle=False)
    source_manifest = json.loads((DATA / "manifest.json").read_text(encoding="utf-8"))
    source_rows = {row["id"]: row for row in source_manifest["samples"]}
    all_scores, choices, probes, verified = {}, {}, [], 0
    torch.set_num_threads(2)
    for selected in fit["models"]:
        name = selected["name"]
        path, rows_path = FIT / (name + "-scores.npy"), FIT / (name + "-groups.json")
        assert digest(path) == selected["scores_sha256"] and digest(rows_path) == selected["groups_sha256"]
        scores = np.load(path, allow_pickle=False)
        rows = json.loads(rows_path.read_text(encoding="utf-8"))
        assert scores.dtype == np.float32 and scores.shape == (len(data),)
        assert len(rows) == len(manifest["groups"])
        rng = np.random.default_rng(fit_plan["subset_seed"])
        for index, (group, row) in enumerate(zip(manifest["groups"], rows)):
            a, b = group["start"], group["start"] + group["count"]
            assert row["index"] == index and row["full"] == ranking_statistics(scores[a:b], costs[a:b], feasible[a:b])
            subset = sample_candidates(costs[a:b], feasible[a:b], rng, fit_plan["subset_candidates"])
            sampled = ranking_statistics(scores[a:b][subset], costs[a:b][subset], feasible[a:b][subset])
            sampled["global_group_choice"] = int(subset[sampled["choice"]])
            assert sampled == row["training_style_subset"]
            verified += 1
        for split in ("train", "val"):
            selected_rows = [row for row in rows if row["split"] == split]
            assert aggregate(selected_rows, "full") == selected["summary"][split]["full"]
            assert aggregate(selected_rows, "training_style_subset") == selected["summary"][split]["training_style_subset"]
        model = from_state(torch.load(ROOT / selected["checkpoint"], map_location="cpu", weights_only=True)).eval()
        with torch.inference_mode():
            for index in plan["cpu_probe_groups"]:
                group = manifest["groups"][index]
                a, b = group["start"], group["start"] + group["count"]
                actual = model(torch.from_numpy(data[a:b]).float() / 255).numpy()
                delta = float(np.abs(actual - scores[a:b]).max())
                same = int(actual.argmax()) == int(scores[a:b].argmax())
                assert delta < plan["runtime_score_max_abs"] and same
                probes.append({"model": name, "group_index": index, "candidates": b - a, "max_score_difference": delta, "same_choice": same})
        all_scores[name] = scores
        choices[name] = {row["index"]: row["full"]["choice"] for row in rows}
        print(json.dumps({"verified_model": name, "groups": len(rows), "cpu_probes": len(plan["cpu_probe_groups"])}), flush=True)
    OUTPUT.mkdir(exist_ok=False)
    shutil.copyfile(DATA / "EasyPortrait-en.pdf", OUTPUT / "EasyPortrait-en.pdf")
    (OUTPUT / "dataset-provenance.json").write_text(json.dumps(manifest["dataset"], indent=2), encoding="utf-8")
    body = ['<p class="note">EasyPortrait · Alexander Kapitanov, Karina Kvanchiani и участники. '
            'Три худших учебных компонента конечной context-модели, по одному на радиус; затем ранее найденная проверочная ошибка. '
            'Это диагностика после обучения, не независимый тест Beauty-ретуши. Эталонный выбор использует скрытые пиксели и недоступен при обработке фотографии. '
            'Показаны конечные обученные состояния +3000, хотя по средней проверочной ошибке лучшим ранее осталось +0.</p>'
            '<p><a href="EasyPortrait-en.pdf">Лицензия</a> · <a href="dataset-provenance.json">Происхождение данных</a></p>']
    records, count, verified_costs = [], 0, 0
    for number, item in enumerate(plan["cases"]):
        index = item["group_index"]
        group = manifest["groups"][index]
        row = source_rows[group["id"]]
        path = local_path(DATA, row["target"])
        assert digest(path) == row["target_sha256"]
        source = read_rgb(path)
        indices = [index] if group["split"] == "train" else next(case["group_indices"] for case in manifest["validation_cases"] if case["id"] == group["id"] and case["radius"] == group["radius"])
        holes = np.zeros(source.shape[:2], bool)
        for i in indices:
            current = manifest["groups"][i]
            x, y = current["origin_xy"]
            holes[y:y + 48, x:x + 48] |= data[current["start"]][6] > 0
        a, b = group["start"], group["start"] + group["count"]
        features = data[a:b]
        support = features[0, 6] > 0
        donor_group = DonorGroup(tuple(group["origin_xy"]), support, features, features[:, 3:6].transpose(0, 2, 3, 1), [], [], np.array([]))
        assert np.array_equal(target_costs(source, donor_group), costs[a:b])
        verified_costs += b - a
        hidden = source.copy()
        hidden[holes] = 0
        outputs = [("original", source, "Исходные пиксели"), ("hidden", hidden, "Скрытый участок")]
        oracle = {i: int(costs[g["start"]:g["start"] + g["count"]].argmin()) for i in indices for g in [manifest["groups"][i]]}
        boundary = {i: manifest["groups"][i]["boundary_choice"] for i in indices}
        for name, picked, label in (("boundary", boundary, "Подбор по границе"), ("oracle", oracle, "Эталонный выбор · НЕ для обработки")):
            outputs.append((name, reconstruct(source, indices, picked, manifest["groups"], data), label))
        for name in all_scores:
            outputs.append((name, reconstruct(source, indices, choices[name], manifest["groups"], data), name))
        gx, gy = group["origin_xy"]
        ys, xs = np.nonzero(support)
        x = int(np.clip(gx + (xs.min() + xs.max()) // 2 - 32, 0, source.shape[1] - 64))
        y = int(np.clip(gy + (ys.min() + ys.max()) // 2 - 32, 0, source.shape[0] - 64))
        measured = {}
        body.append(f'<h2>{item["reason"]} · {group["radius"]} px</h2><p>{group["id"]}</p><div class="row detail">')
        for name, rgb, label in outputs:
            filename = f'{number}-{name}.png'
            Image.fromarray(rgb[y:y + 64, x:x + 64]).save(OUTPUT / filename)
            body.append(figure(filename, label))
            count += 1
            if name in ("original", "hidden"):
                continue
            assert np.array_equal(rgb[~holes], source[~holes])
            difference = (rgb[gy:gy + 48, gx:gx + 48].astype(np.int16) - source[gy:gy + 48, gx:gx + 48])[support]
            measured[name] = {"component_mae_rgb8": float(np.abs(difference).mean()), "component_signed_mean_rgb8": float(difference.mean()),
                              "component_max_channel_error_rgb8": int(np.abs(difference).max()), "whole_case": observations(source, rgb, holes)}
        body.append('</div>')
        records.append({**item, "id": group["id"], "radius": group["radius"], "split": group["split"], "component_metrics": measured})
    path = OUTPUT / "index.html"
    path.write_text(page("Heal: ошибки на учебных примерах", ''.join(body)), encoding="utf-8")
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
            target = (OUTPUT / href).resolve()
            assert target.is_relative_to(OUTPUT) and target.is_file()
        for index, name in ((0, "training-small"), (2, "training-large"), (3, "known-validation")):
            tab.locator("h2").nth(index).evaluate("node => node.scrollIntoView({block:'start'})")
            tab.screenshot(path=str(OUTPUT / (name + ".png")))
        browser.close()
    assert not errors and not remote
    result = {"completed": True, "plan_sha256": digest(PLAN), "fit_summary_sha256": digest(FIT_SUMMARY),
              "verified_group_statistics": verified, "verified_visual_candidate_costs": verified_costs,
              "cpu_probes": probes, "cases": records, "images_loaded": count, "external_requests": remote,
              "javascript_errors": errors, "production_enabled": False, "professional_quality_verified": False}
    (OUTPUT / "report.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    with SUMMARY.open("x", encoding="utf-8") as stream:
        json.dump({**result, "report_sha256": digest(OUTPUT / "report.json")}, stream, indent=2)
    print(json.dumps({"completed": True, "summary_sha256": digest(SUMMARY), "verified_group_statistics": verified, "visual_costs": verified_costs}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "run"))
    prepare() if parser.parse_args().action == "prepare" else run()
