"""Fixed follow-up: soft-mask composition of all sixty saved native predictions."""
import argparse
import json
from pathlib import Path
import urllib.request

import numpy as np
from PIL import Image

from beautystudio.model_store import ROOT, digest
from scripts.evaluate_heal_footprint import OUTPUT as MASK_OUTPUT, cohorts
from scripts.evaluate_multihead import OUTPUT as RAW_OUTPUT, PLAN as RAW_PLAN, checked_plan
from training.data import local_path, read_rgb
from training.multihead_blend import blend
from training.retouch_footprint import footprint, native_window

PLAN = ROOT / "data/examples/multihead-blend-plan-v1.json"
OUTPUT = ROOT / ".artifacts/multihead-blend-v1"
REVISION = "2de19727ac8ea3d39d769b8aea0680d0e5a7ce89"
REFERENCE = "rust/pm-gpu-engine/src/shaders/retouch_composite.wgsl"


def prepare():
    checked_plan()
    references = ROOT / ".artifacts/multihead-reference-v1"
    references.mkdir(exist_ok=True)
    reference = references / "retouch_composite.wgsl"
    url = f"https://raw.githubusercontent.com/chocotan/pixelmaster/{REVISION}/{REFERENCE}"
    if not reference.exists():
        with urllib.request.urlopen(url, timeout=30) as response:
            data = response.read(500000)
        if b"MODE_BLEMISH_MULTIHEAD" not in data or len(data) >= 500000:
            raise ValueError("Unexpected reference source.")
        reference.write_bytes(data)
    plan = {"protocol": "native-multihead-soft-blend-v1", "parent_plan_sha256": digest(RAW_PLAN),
            "raw_report_sha256": digest(RAW_OUTPUT / "report.json"), "source_reference_url": url,
            "source_reference_sha256": digest(reference), "reference_license": "GPL-3.0-or-later; read only, not executed or bundled",
            "composition": "Native central 384 pixels of 512 prediction. Full overall/acne/spot strength; texture recovery zero. Alpha=max(three learned masks), discarded at <=1e-4 and outside source-only support. Linear RGB endpoint blend in sRGB encoded space, rounded to RGB8.",
            "correction_to_parent": "The parent's raw endpoint and 0.5 hard gate are diagnostic ablations, not the author's soft-mask pipeline. Source-mask conditioning does not replace learned-output-mask composition.",
            "strength": 1., "cases": 20, "compositions": 60, "new_model_inferences": 0,
            "threshold_tuning": False, "expert_verified": False, "production_enabled": False,
            "limitations": ["Sequential exploratory follow-up on previously inspected development data.",
                            "No reproduction of the author's preceding stages, source ROI/segmentation or Gaussian texture recovery.",
                            "Partial clinical SCIN views and nonexpert sparse drafts are not Beauty validation.",
                            "Changed pixels do not establish restored defects, retained pores or identity."],
            "code_sha256": {name: digest(ROOT / name) for name in (
                "training/multihead_blend.py", "scripts/evaluate_multihead_blend.py")}}
    if PLAN.exists():
        if json.loads(PLAN.read_text(encoding="utf-8")) != plan:
            raise ValueError("Existing blend plan differs.")
    else:
        with PLAN.open("x", encoding="utf-8") as stream:
            json.dump(plan, stream, indent=2)
    print(json.dumps({"plan_sha256": digest(PLAN)}))


def checked_blend_plan():
    _, parent = checked_plan()
    plan = json.loads(PLAN.read_text(encoding="utf-8"))
    assert plan["parent_plan_sha256"] == digest(RAW_PLAN)
    assert plan["raw_report_sha256"] == digest(RAW_OUTPUT / "report.json")
    for path, checksum in plan["code_sha256"].items():
        assert digest(ROOT / path) == checksum
    return plan, parent


def run(output):
    plan, parent = checked_blend_plan()
    raw_report = json.loads((RAW_OUTPUT / "report.json").read_text(encoding="utf-8"))
    assert raw_report["completed"] and len(raw_report["rows"]) == plan["compositions"]
    masks_report = json.loads((MASK_OUTPUT / "report.json").read_text(encoding="utf-8"))
    mask_checksums = {row["id"]: row["mask_sha256"] for row in masks_report["samples"]}
    indexed = {row["id"]: row for row in parent["samples"]}
    output.mkdir(parents=True, exist_ok=False)
    report = {"plan_sha256": digest(PLAN), "completed": False, "rows": [], "new_model_inferences": 0,
              "production_enabled": False, "restoration_quality_established": False}
    base = (ROOT / parent["manifest"]).parent
    for record in raw_report["rows"]:
        row = indexed[record["id"]]
        source_path, labels_path = local_path(base, row["image"]), local_path(base, row["labels"])
        assert digest(source_path) == row["image_sha256"] and digest(labels_path) == row["labels_sha256"]
        source = read_rgb(source_path)
        labels = np.asarray(Image.open(labels_path))
        mask_path = MASK_OUTPUT / row["id"] / "source-masks.npz"
        assert digest(mask_path) == mask_checksums[row["id"]]
        with np.load(mask_path, allow_pickle=False) as masks:
            support = native_window(masks[record["mask"]], row["origin_xy"], 384) > 0
        tag = f'{record["mask"]}-{record["context"]}'
        raw_path = RAW_OUTPUT / row["id"] / (tag + ".npy")
        assert digest(raw_path) == record["raw_sha256"]
        raw = np.load(raw_path, allow_pickle=False)
        result, alpha = blend(source, raw, support, plan["strength"])
        folder = output / row["id"]
        folder.mkdir(exist_ok=True)
        path = folder / (tag + ".png")
        Image.fromarray(result).save(path)
        report["rows"].append({"id": row["id"], "split": row["split"], "region_scope": row["region_scope"],
                               "context": record["context"], "mask": record["mask"], "result_sha256": digest(path),
                               "metrics": footprint(source, result, labels, support),
                               "alpha_mean_by_group": {name: float(alpha[labels == value].mean()) if (labels == value).any() else None
                                                       for name, value in (("candidate", 1), ("retain", 0), ("unknown", 255))}})
    report["variants"] = [{"context": 512, "mask": mask,
                           "cohorts": cohorts([row for row in report["rows"] if row["mask"] == mask])}
                          for mask in parent["mask_variants"]]
    report["completed"] = True
    (output / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"report_sha256": digest(output / "report.json"), "compositions": len(report["rows"]),
                      "validation": [{"mask": row["mask"], "metrics": row["cohorts"]["validation"]} for row in report["variants"]]}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "run"))
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    prepare() if args.action == "prepare" else run(args.output.resolve())
