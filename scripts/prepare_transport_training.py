"""Cache source-only donor inputs and separate reconstruction-cost training labels."""
import argparse
import json
import shutil

import numpy as np
from PIL import Image

from beautystudio.model_store import ROOT, digest
from scripts.diagnose_transport_composition import OUTPUT as DIAGNOSTIC, PLAN as COMPOSITION_PLAN, checked as parent_checked, corrected_groups
from scripts.evaluate_local_repair import cases
from training.data import local_path, read_rgb
from training.repair_data import make_holes
from training.repair_transport import target_costs
from training.train_local_repair import DATA

PLAN = ROOT / "data/examples/native-transport-ranking-data-plan-v1.json"
OUTPUT = ROOT / "data/local/native-transport-ranking-v1"


def prepare():
    _, manifest = parent_checked()
    plan = {"protocol": "native-transport-ranking-data-v1", "parent_plan_sha256": digest(COMPOSITION_PLAN),
            "composition_report_sha256": digest(DIAGNOSTIC / "report.json"), "source_manifest_sha256": digest(DATA / "manifest.json"),
            "seed": 20261223, "training": "All 1024 existing native 256 crops from 512 train subjects. One independently sampled hole per crop/radius 3,6,12. Explicitly record unavailable donor groups.",
            "validation": "All prior 192 masks on 64 native 512 crops from 32 development subjects; three components per mask, no new test access.",
            "features": "uint8 N,9,48,48: visible target RGB, composed candidate RGB, component mask, target-known mask, donor-known mask. All RGB is source-only; labels stored separately.",
            "label": "RGB8 reconstruction MAE plus 0.2 boundary/interior gradient error, one cost per candidate.",
            "minimum_train_group_fraction": .9, "minimum_train_subjects": 500,
            "source_dataset": manifest["dataset"], "code_sha256": {name: digest(ROOT / name) for name in (
                "scripts/prepare_transport_training.py", "training/repair_data.py", "training/transport_ranker.py")},
            "production_enabled": False, "professional_targets": False, "reserved_test_images_opened": False}
    with PLAN.open("x", encoding="utf-8") as stream:
        json.dump(plan, stream, indent=2)
    print(json.dumps({"plan_sha256": digest(PLAN)}))


def checked():
    _, manifest = parent_checked()
    plan = json.loads(PLAN.read_text(encoding="utf-8"))
    assert digest(COMPOSITION_PLAN) == plan["parent_plan_sha256"] and digest(DATA / "manifest.json") == plan["source_manifest_sha256"]
    assert digest(DIAGNOSTIC / "report.json") == plan["composition_report_sha256"]
    for path, checksum in plan["code_sha256"].items():
        assert digest(ROOT / path) == checksum
    return plan, manifest


def run():
    plan, source_manifest = checked()
    OUTPUT.mkdir(exist_ok=False)
    rng = np.random.default_rng(plan["seed"])
    records, labels, rejected, count = [], [], [], 0
    validation_cases = []
    with (OUTPUT / "inputs.bin").open("xb") as stream:
        def append(row, radius, source, holes, split):
            nonlocal count
            skin_path = local_path(DATA, row["skin"])
            assert digest(skin_path) == row["skin_sha256"]
            skin = np.asarray(Image.open(skin_path)) > 0
            groups = corrected_groups(source, holes, skin)
            indices = []
            for component, group in enumerate(groups):
                inputs = np.ascontiguousarray(group.inputs)
                stream.write(inputs.tobytes())
                cost = target_costs(source, group)
                assert len(inputs) == len(cost) and np.isfinite(cost).all()
                labels.append(cost)
                indices.append(len(records))
                records.append({"id": row["id"], "subject_id": row["subject_id"], "radius": radius, "component": component,
                                "split": split, "start": count, "count": len(inputs), "origin_xy": list(group.origin_xy),
                                "offsets_xy": group.offsets_xy, "boundary_choice": int(group.boundary_scores.argmin())})
                count += len(inputs)
            return indices

        train = [row for row in source_manifest["samples"] if row["split"] == "train"]
        assert len(train) == 1024
        for index, row in enumerate(train):
            image_path = local_path(DATA, row["target"])
            assert digest(image_path) == row["target_sha256"]
            source = read_rgb(image_path)
            skin = np.asarray(Image.open(local_path(DATA, row["skin"]))) > 0
            for radius in (3, 6, 12):
                holes, geometry = make_holes(skin, rng, radius=radius, count=1)
                try:
                    append(row, radius, source, holes, "train")
                    records[-1]["centers_xy"] = geometry["centers_xy"]
                except ValueError as error:
                    rejected.append({"id": row["id"], "subject_id": row["subject_id"], "radius": radius, "reason": str(error)})
            if (index + 1) % 128 == 0:
                print(json.dumps({"train_crops": index + 1, "groups": len(records), "rejected": len(rejected)}), flush=True)
        for row, case, source, holes in cases(source_manifest):
            indices = append(row, case["radius"], source, holes, "val")
            assert len(indices) == 3
            validation_cases.append({"id": row["id"], "radius": case["radius"], "target": row["target"],
                                     "target_sha256": row["target_sha256"], "mask": case["mask"], "mask_sha256": case["mask_sha256"],
                                     "group_indices": indices})
    np.save(OUTPUT / "costs.npy", np.concatenate(labels), allow_pickle=False)
    train_groups = [row for row in records if row["split"] == "train"]
    train_people = {row["subject_id"] for row in train_groups}
    val_people = {row["subject_id"] for row in records if row["split"] == "val"}
    assert not train_people & val_people
    assert len(train_groups) >= 3072 * plan["minimum_train_group_fraction"] and len(train_people) >= plan["minimum_train_subjects"]
    license_files = []
    for item in source_manifest["license_files"]:
        source = local_path(DATA, item["path"])
        assert digest(source) == item["sha256"]
        shutil.copyfile(source, OUTPUT / source.name)
        license_files.append({"path": source.name, "sha256": digest(OUTPUT / source.name)})
    manifest = {"plan_sha256": digest(PLAN), "inputs_shape": [count, 9, 48, 48], "inputs_dtype": "uint8",
                "inputs_sha256": digest(OUTPUT / "inputs.bin"), "costs_sha256": digest(OUTPUT / "costs.npy"),
                "groups": records, "validation_cases": validation_cases, "rejected_training_groups": rejected,
                "train_groups": len(train_groups), "train_subjects": len(train_people), "validation_subjects": len(val_people),
                "dataset": source_manifest["dataset"], "license_files": license_files, "reserved_test_images_opened": False}
    (OUTPUT / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps({"manifest_sha256": digest(OUTPUT / "manifest.json"), "train_groups": len(train_groups),
                      "train_subjects": len(train_people), "candidates": count, "rejected": len(rejected)}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "run"))
    prepare() if parser.parse_args().action == "prepare" else run()
