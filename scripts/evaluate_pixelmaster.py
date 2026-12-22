"""Frozen independent development evaluation; never reads reserved test images."""
import argparse
import json
import socket
import time

import numpy as np
from PIL import Image

from beautystudio.model_store import ROOT, digest
from training.data import local_path
from training.paired_data import read_pair
from training.pixelmaster_candidate import CATALOG_SHA256, PixelMasterCandidate, compose

PLAN = ROOT / "data/examples/pixelmaster-evaluation-plan-v1.json"
OUTPUT = ROOT / ".artifacts/pixelmaster-evaluation-v1"
FILES = ("image", "target", "editable_mask", "protected_mask")


def prepare():
    if OUTPUT.exists():
        raise ValueError("An evaluation already exists.")
    datasets = {}
    for task in ("dodge-burn", "skin-tone"):
        path = ROOT / f"data/local/portrait-{task}-mixture-v2/manifest.json"
        manifest = json.loads(path.read_text(encoding="utf-8"))
        rows = [dict(row) for row in manifest["samples"] if row["split"] == "validation"]
        if len(rows) != 128 or len({row["subject_id"] for row in rows}) != 32:
            raise ValueError("Unexpected development cohort.")
        for row in rows:
            row["files_sha256"] = {key: digest(local_path(path.parent, row[key])) for key in FILES}
        datasets[task] = {"manifest": str(path.relative_to(ROOT)).replace("\\", "/"),
                          "manifest_sha256": digest(path), "dataset": manifest["dataset"],
                          "samples": sorted(rows, key=lambda row: row["id"])}
    code = ["scripts/evaluate_pixelmaster.py", "training/pixelmaster_candidate.py", "training/paired_data.py", "training/data.py"]
    plan = {"protocol": "pixelmaster-development-evaluation-v1", "catalog_sha256": CATALOG_SHA256,
            "code_sha256": {path: digest(ROOT / path) for path in code}, "datasets": datasets,
            "experiments": [{"model": "neutral_gray", "dataset": "dodge-burn", "selection": "all", "paired": True},
                            {"model": "face_skin_unify", "dataset": "skin-tone", "selection": "all", "paired": True},
                            {"model": "qyg", "dataset": "dodge-burn", "selection": "identity", "paired": False},
                            {"model": "blemish", "dataset": "dodge-burn", "selection": "identity", "paired": False}],
            "device": "dml", "strength": 1., "spatial_size": [384, 384],
            "composition": "Clip raw RGB endpoint; apply once within hard editable mask excluding protected pixels.",
            "gates": {"correction_improvement_min": .1, "identity_mean_change_max_rgb8": .5,
                      "identity_worst_mean_change_max_rgb8": 1., "outside_and_protected_max_rgb8": 0},
            "limitations": ["Original photographs are synthetic reversibility targets, not expert retouch targets.",
                            "Repeated development cohort; not a new held-out test.",
                            "384px dynamic inference; not reproduction of author's 512/1024 face/head pipeline.",
                            "Qyg and blemish have no paired targets here. Changes to originals are observations, not false-positive labels.",
                            "Upstream teacher targets and complete data rights unverified."]}
    with PLAN.open("x", encoding="utf-8") as stream:
        json.dump(plan, stream, indent=2)
    print(json.dumps({"plan_sha256": digest(PLAN), "inferences": 320}))


def checked_plan():
    plan = json.loads(PLAN.read_text(encoding="utf-8"))
    if digest(ROOT / "data/examples/pixelmaster-assets-v1.json") != plan["catalog_sha256"]:
        raise ValueError("Model assets changed.")
    for path, checksum in plan["code_sha256"].items():
        if digest(ROOT / path) != checksum:
            raise ValueError("Frozen evaluation code changed.")
    for item in plan["datasets"].values():
        if digest(ROOT / item["manifest"]) != item["manifest_sha256"]:
            raise ValueError("Dataset manifest changed.")
    return plan


def measurements(source, target, result, raw, editable, protected):
    delta = np.abs(result.astype(np.int32) - source.astype(np.int32))
    raw8 = np.rint(np.clip(raw, 0, 1) * 255).astype(np.int32)
    return {"before_mae_rgb8": float(np.abs(source.astype(np.int32) - target)[editable].mean()),
            "after_mae_rgb8": float(np.abs(result.astype(np.int32) - target)[editable].mean()),
            "editable_mean_change_rgb8": float(delta[editable].mean()),
            "editable_max_change_rgb8": int(delta[editable].max()),
            "outside_max_change_rgb8": int(delta[~editable].max(initial=0)),
            "protected_max_change_rgb8": int(delta[protected].max(initial=0)),
            "raw_outside_mean_change_rgb8": float(np.abs(raw8 - source)[~editable].mean()),
            "raw_outside_max_change_rgb8": int(np.abs(raw8 - source)[~editable].max(initial=0)),
            "raw_min": float(raw.min()), "raw_max": float(raw.max())}


def summarize(rows, paired, gates):
    summary = {"count": len(rows), "outside_max_change_rgb8": max(row["outside_max_change_rgb8"] for row in rows),
               "protected_max_change_rgb8": max(row["protected_max_change_rgb8"] for row in rows),
               "raw_outside_max_change_rgb8": max(row["raw_outside_max_change_rgb8"] for row in rows),
               "editable_mean_change_rgb8": float(np.mean([row["editable_mean_change_rgb8"] for row in rows])),
               "paired_quality_evaluated": paired}
    if paired:
        correction = [row for row in rows if row["pair_kind"] == "correction"]
        identity = [row for row in rows if row["pair_kind"] == "identity"]
        before = float(np.mean([row["before_mae_rgb8"] for row in correction]))
        after = float(np.mean([row["after_mae_rgb8"] for row in correction]))
        unchanged = float(np.mean([row["editable_mean_change_rgb8"] for row in identity]))
        worst = max(row["editable_mean_change_rgb8"] for row in identity)
        improvement = 1 - after / before
        summary.update(correction_mean_before_rgb8=before, correction_mean_after_rgb8=after,
                       correction_error_improvement=improvement, identity_mean_change_rgb8=unchanged,
                       identity_worst_mean_change_rgb8=worst,
                       passed=bool(improvement >= gates["correction_improvement_min"]
                                   and unchanged <= gates["identity_mean_change_max_rgb8"]
                                   and worst <= gates["identity_worst_mean_change_max_rgb8"]
                                   and summary["outside_max_change_rgb8"] == summary["protected_max_change_rgb8"] == 0))
    return summary


def run():
    plan = checked_plan()
    OUTPUT.mkdir(exist_ok=False)
    report = {"protocol": plan["protocol"], "plan_sha256": digest(PLAN), "completed": False,
              "production_enabled": False, "test_images_opened": False,
              "network_attempts": [], "network_check_scope": "Python socket.connect intercepted; native runtime not instrumented",
              "experiments": [], "limitations": plan["limitations"]}
    connect = socket.socket.connect
    def deny_network(instance, address):
        report["network_attempts"].append(str(address[0]))
        raise RuntimeError("Network disabled during local evaluation")
    socket.socket.connect = deny_network
    try:
        for experiment in plan["experiments"]:
            started = time.perf_counter()
            name, dataset = experiment["model"], plan["datasets"][experiment["dataset"]]
            base = (ROOT / dataset["manifest"]).parent
            destination = OUTPUT / name
            destination.mkdir()
            candidate = PixelMasterCandidate(name, plan["device"])
            rows = []
            for row in dataset["samples"]:
                if experiment["selection"] == "identity" and row["pair_kind"] != "identity":
                    continue
                if row["split"] != "validation":
                    raise ValueError("Only frozen development samples may be opened.")
                for key in FILES:
                    if digest(local_path(base, row[key])) != row["files_sha256"][key]:
                        raise ValueError("Frozen input, mask or target changed.")
                source, target, editable, protected = read_pair(base, row)
                support = editable & ~protected
                # Only image and the source-derived support enter the network.
                prediction = candidate.predict(source.astype(np.float32) / 255,
                                               support.astype(np.float32) if candidate.channels == 4 else None)
                result = compose(source, prediction, support, plan["strength"])
                np.save(destination / (row["id"] + ".npy"), prediction, allow_pickle=False)
                Image.fromarray(result).save(destination / (row["id"] + ".png"))
                record = {"id": row["id"], "subject_id": row["subject_id"], "pair_kind": row["pair_kind"],
                          **measurements(source, target, result, prediction, editable, protected),
                          "result_sha256": digest(destination / (row["id"] + ".png")),
                          "raw_sha256": digest(destination / (row["id"] + ".npy"))}
                rows.append(record)
                if len(rows) % 32 == 0:
                    print(json.dumps({"model": name, "processed": len(rows)}), flush=True)
            item = {**experiment, "device": candidate.device, "fallback": candidate.fallback,
                    "weight_sha256": candidate.weight_sha256, "seconds": time.perf_counter() - started,
                    "summary": summarize(rows, experiment["paired"], plan["gates"]), "rows": rows}
            candidate.close()
            report["experiments"].append(item)
            (OUTPUT / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
            print(json.dumps({"model": name, **item["summary"]}), flush=True)
    finally:
        socket.socket.connect = connect
    report["completed"] = True
    (OUTPUT / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"completed": True, "report_sha256": digest(OUTPUT / "report.json")}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "run"))
    args = parser.parse_args()
    prepare() if args.action == "prepare" else run()
