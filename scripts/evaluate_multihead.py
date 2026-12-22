"""Frozen native-context evaluation of a six-output model and its explicit localization heads."""
import argparse
import json
from pathlib import Path
import socket
import time

import numpy as np
from PIL import Image

from beautystudio.model_store import ROOT, digest
from scripts.evaluate_heal_footprint import OUTPUT as MASK_OUTPUT, PLAN as MASK_PLAN, checked_plan as mask_plan, context_inputs
from training.data import local_path, read_rgb
from training.multihead_candidate import ASSETS_SHA, MultiheadCandidate
from training.multihead_metrics import aggregate_localization, localization
from training.pixelmaster_candidate import compose
from training.retouch_footprint import aggregate, footprint

PLAN = ROOT / "data/examples/multihead-evaluation-plan-v3.json"
OUTPUT = ROOT / ".artifacts/multihead-evaluation-v3"


def inputs_for(rgb, mask, row, size):
    if size != 512:
        raise ValueError("The published graph has a fixed 512x512 input; context cannot be 1024.")
    image, support, offset = context_inputs(rgb, mask, row, 1024)
    return image[256:768, 256:768].copy(), support[256:768, 256:768].copy(), offset - 256


def prepare():
    parent = mask_plan()
    previous = json.loads((MASK_OUTPUT / "report.json").read_text(encoding="utf-8"))
    assert previous["completed"] and previous["plan_sha256"] == digest(MASK_PLAN)
    paths = ["scripts/evaluate_multihead.py", "training/multihead_candidate.py", "training/multihead_metrics.py"]
    result = {"protocol": "native-multihead-localization-v3", "parent_plan_sha256": digest(MASK_PLAN),
              "source_masks_report_sha256": digest(MASK_OUTPUT / "report.json"), "catalog_sha256": ASSETS_SHA,
              "context_sizes": [512], "mask_variants": parent["mask_variants"], "head_threshold": .5,
              "application_modes": ["endpoint", "localized"], "device": "dml",
              "localization_heads": ["combined", "acne", "spot"], "selection_head": "combined",
              "localization_gates": parent["gates"], "code_sha256": {path: digest(ROOT / path) for path in paths},
              "localization_note": "All three learned masks scored at fixed 0.5. Sparse candidate draft is a mixed cosmetic class; subtype-specific scores are descriptive, not subtype ground truth.",
              "application_note": "Endpoint is already trained/gated RGB; localized additionally applies it only where combined learned mask >=0.5. No second soft-mask multiplication.",
              "limitations": parent["limitations"] + ["Sequential follow-up after the RGB-only model failed. Not an independent confirmatory test.",
                                                      "Threshold 0.5 is fixed, not calibrated; an edit or selected center does not prove correct restoration."],
              "previous_failed_plan_sha256": digest(ROOT / "data/examples/multihead-evaluation-plan-v2.json"),
              "revision_reason": "Actual ONNX contract: [batch,4,512,512] to [batch,6,512,512]. V1 stopped on its first 1024 input after three 512 inputs. V2 erroneously rejected symbolic batch during initialization, with zero inference. V3 accepts the inspected symbolic batch and fixed spatial size. No quality-based selection or data changes.",
              "production_enabled": False, "expert_verified": False}
    if PLAN.exists():
        if json.loads(PLAN.read_text(encoding="utf-8")) != result:
            raise ValueError("Existing multihead plan differs.")
    else:
        with PLAN.open("x", encoding="utf-8") as stream:
            json.dump(result, stream, indent=2)
    print(json.dumps({"plan_sha256": digest(PLAN), "inferences": 60, "rgb_compositions": 120}))


def checked_plan():
    parent = mask_plan()
    plan = json.loads(PLAN.read_text(encoding="utf-8"))
    if (digest(MASK_PLAN) != plan["parent_plan_sha256"]
            or digest(MASK_OUTPUT / "report.json") != plan["source_masks_report_sha256"]
            or digest(ROOT / "data/examples/pixelmaster-multihead-assets-v1.json") != plan["catalog_sha256"]):
        raise ValueError("Parent source masks or model publication changed.")
    for path, checksum in plan["code_sha256"].items():
        if digest(ROOT / path) != checksum:
            raise ValueError("Frozen multihead source changed.")
    return plan, parent


def summary(rows):
    selections = {"all": rows}
    for split in ("train", "validation"):
        selections[split] = [row for row in rows if row["split"] == split]
        for region in ("face-fragment", "body"):
            selections[split + "-" + region] = [row for row in rows if row["split"] == split and row["region_scope"] == region]
    result = {}
    for key, selected in selections.items():
        if not selected:
            continue
        result[key] = {"localization": {name: aggregate_localization([row["localization"][name] for row in selected])
                                         for name in ("combined", "acne", "spot")},
                       "application": {mode: aggregate([row["application"][mode]["metrics"] for row in selected])
                                        for mode in ("endpoint", "localized")}}
    return result


def run(output):
    plan, parent = checked_plan()
    output.mkdir(parents=True, exist_ok=False)
    previous = json.loads((MASK_OUTPUT / "report.json").read_text(encoding="utf-8"))
    masks_info = {row["id"]: row for row in previous["samples"]}
    report = {"protocol": plan["protocol"], "plan_sha256": digest(PLAN), "completed": False, "rows": [],
              "production_enabled": False, "restoration_quality_established": False, "reserved_test_images_opened": False,
              "network_attempts": [], "network_scope": "Python socket.connect intercepted; native runtime not instrumented",
              "limitations": plan["limitations"]}
    connect = socket.socket.connect
    def deny_network(instance, address):
        report["network_attempts"].append(str(address[0]))
        raise RuntimeError("Network disabled during local evaluation")
    socket.socket.connect = deny_network
    candidate = None
    try:
        candidate = MultiheadCandidate(plan["device"], profile_prefix=output / "onnx")
        for index, row in enumerate(parent["samples"]):
            started = time.perf_counter()
            base = (ROOT / parent["manifest"]).parent
            for path, checksum in ((ROOT / row["source_image"], row["source_image_sha256"]),
                                   (local_path(base, row["image"]), row["image_sha256"]),
                                   (local_path(base, row["labels"]), row["labels_sha256"])):
                assert digest(path) == checksum
            mask_file = MASK_OUTPUT / row["id"] / "source-masks.npz"
            assert digest(mask_file) == masks_info[row["id"]]["mask_sha256"]
            rgb, crop = read_rgb(ROOT / row["source_image"]), read_rgb(local_path(base, row["image"]))
            labels = np.asarray(Image.open(local_path(base, row["labels"])))
            folder = output / row["id"]
            folder.mkdir()
            with np.load(mask_file, allow_pickle=False) as masks:
                for size in plan["context_sizes"]:
                    for mask_name in plan["mask_variants"]:
                        inputs, mask, offset = inputs_for(rgb, masks[mask_name], row, size)
                        predicted = candidate.predict_all(inputs, mask)[offset:offset + 384, offset:offset + 384].copy()
                        support = mask[offset:offset + 384, offset:offset + 384] > 0
                        tag = f"{mask_name}-{size}"
                        np.save(folder / (tag + ".npy"), predicted, allow_pickle=False)
                        record = {"id": row["id"], "split": row["split"], "region_scope": row["region_scope"],
                                  "context": size, "mask": mask_name, "raw_sha256": digest(folder / (tag + ".npy")),
                                  "localization": {name: localization(predicted[..., 3 + head], labels, plan["head_threshold"])
                                                   for head, name in enumerate(plan["localization_heads"])}, "application": {}}
                        for mode in plan["application_modes"]:
                            selected = support if mode == "endpoint" else support & (predicted[..., 3] >= plan["head_threshold"])
                            result = compose(crop, predicted[..., :3], selected)
                            path = folder / (tag + "-" + mode + ".png")
                            Image.fromarray(result).save(path)
                            record["application"][mode] = {"metrics": footprint(crop, result, labels, selected), "result_sha256": digest(path)}
                        report["rows"].append(record)
            (output / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
            print(json.dumps({"processed": index + 1, "id": row["id"], "seconds": time.perf_counter() - started}), flush=True)
        report["variants"] = [{"context": size, "mask": name,
                               "cohorts": summary([row for row in report["rows"] if row["context"] == size and row["mask"] == name])}
                              for size in plan["context_sizes"] for name in plan["mask_variants"]]
        report["actual_device"], report["fallback"] = candidate.device, candidate.fallback
        candidate.close()
        report["profiles"] = [{"path": Path(path).name, "sha256": digest(Path(path))} for path in candidate.profile_paths]
        candidate = None
        report["completed"] = True
        (output / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    finally:
        if candidate is not None:
            candidate.close()
        socket.socket.connect = connect
    print(json.dumps({"completed": True, "inferences": len(report["rows"]), "rgb_compositions": 2 * len(report["rows"]),
                      "report_sha256": digest(output / "report.json")}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "run"))
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    prepare() if args.action == "prepare" else run(args.output.resolve())
