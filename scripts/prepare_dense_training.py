"""Cache expanded observed donors for the same training groups, with separate texture labels."""
import argparse
import json
import shutil

import numpy as np
from PIL import Image

from beautystudio.model_store import ROOT, digest
from scripts.diagnose_dense_transport import checked as dense_checked, PLAN as DENSE_PLAN, SUMMARY as DENSE_SUMMARY
from training.data import local_path, read_rgb
from training.dense_transport import candidates, diagnostic_labels
from training.repair_data import make_holes
from training.train_local_repair import DATA
from training.train_transport_ranker import checked as old_checked, CACHE as OLD_CACHE

PLAN = ROOT / "data/examples/native-dense-ranking-data-plan-v1.json"
OUTPUT = ROOT / "data/local/native-dense-ranking-v1"


def prepare():
    _, source = dense_checked()
    _, old = old_checked()
    assert old["train_groups"] == 3069
    result = {"protocol": "native-dense-ranking-data-v1", "dense_plan_sha256": digest(DENSE_PLAN),
              "dense_summary_sha256": digest(DENSE_SUMMARY), "source_manifest_sha256": digest(DATA / "manifest.json"),
              "old_manifest_sha256": digest(OLD_CACHE / "manifest.json"),
              "training": "Reuse precisely the 3069 old training groups and their frozen centres, 512 people. Preserve the three old rejected groups as exclusions; no replacements.",
              "validation": "Same 576 components in 192 development cases, 32 people. Validate candidates and labels against the frozen dense diagnostic.",
              "input": "Source-only uint8 N,9,48,48. No hidden target pixels in model inputs.",
              "labels": "Separate float32 reconstruction costs and boolean texture-feasible labels from the hidden reference, never inference inputs. Feasible: energy ratio 0.85..1.15; flat target requires exact zero energy.",
              "source_dataset": source["dataset"],
              "code_sha256": {name: digest(ROOT / name) for name in ("scripts/prepare_dense_training.py", "training/dense_transport.py", "training/repair_data.py")},
              "production_enabled": False, "professional_targets": False, "reserved_test_images_opened": False}
    with PLAN.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2)
    print(json.dumps({"plan_sha256": digest(PLAN)}))


def checked():
    _, source = dense_checked()
    plan = json.loads(PLAN.read_text(encoding="utf-8"))
    for path, checksum in plan["code_sha256"].items():
        assert digest(ROOT / path) == checksum
    assert digest(DENSE_PLAN) == plan["dense_plan_sha256"] and digest(DENSE_SUMMARY) == plan["dense_summary_sha256"]
    assert digest(DATA / "manifest.json") == plan["source_manifest_sha256"]
    assert digest(OLD_CACHE / "manifest.json") == plan["old_manifest_sha256"]
    old = json.loads((OLD_CACHE / "manifest.json").read_text(encoding="utf-8"))
    return plan, source, old


def run():
    plan, source_manifest, old = checked()
    # Upper bound for all 3645 groups at 288 candidates, plus 2 GiB for metadata.
    required = len(old["groups"]) * 288 * 9 * 48 * 48 + 2 * 1024 ** 3
    if shutil.disk_usage(ROOT).free < required:
        raise RuntimeError("Not enough disk space for the bounded dense cache; nothing written.")
    assert digest(OLD_CACHE / "inputs.bin") == old["inputs_sha256"] and digest(OLD_CACHE / "costs.npy") == old["costs_sha256"]
    old_inputs = np.memmap(OLD_CACHE / "inputs.bin", mode="r", dtype=np.uint8, shape=tuple(old["inputs_shape"]))
    old_costs = np.load(OLD_CACHE / "costs.npy", mmap_mode="r", allow_pickle=False)
    OUTPUT.mkdir(exist_ok=False)
    diagnostic = json.loads((ROOT / ".artifacts/native-dense-transport-v1/report.json").read_text(encoding="utf-8"))
    dense_summary = json.loads(DENSE_SUMMARY.read_text(encoding="utf-8"))
    assert digest(ROOT / ".artifacts/native-dense-transport-v1/report.json") == dense_summary["report_sha256"]
    val_records = {(c["id"], c["radius"]): c["components"] for c in diagnostic["cases"]}
    source_rows = {row["id"]: row for row in source_manifest["samples"]}
    records, costs, texture, count, verified = [], [], [], 0, 0
    current, loaded = None, None
    rng = np.random.default_rng(20261224)
    with (OUTPUT / "inputs.bin").open("xb") as stream:
        for index, previous in enumerate(old["groups"]):
            row = source_rows[previous["id"]]
            if current != row["id"]:
                image_path, skin_path = local_path(DATA, row["target"]), local_path(DATA, row["skin"])
                assert digest(image_path) == row["target_sha256"] and digest(skin_path) == row["skin_sha256"]
                loaded = read_rgb(image_path), np.asarray(Image.open(skin_path)) > 0
                current = row["id"]
            source, skin = loaded
            if previous["split"] == "train":
                holes, geometry = make_holes(skin, rng, radius=previous["radius"], centers=previous["centers_xy"], count=1)
                assert geometry["centers_xy"] == previous["centers_xy"]
                group = candidates(source, holes, skin)[0]
            else:
                case = next(c for c in row["cases"] if c["radius"] == previous["radius"])
                mask_path = local_path(DATA, case["mask"])
                assert digest(mask_path) == case["mask_sha256"]
                holes = np.asarray(Image.open(mask_path)) > 0
                # Cache the full case once for its three consecutive components.
                if previous["component"] == 0:
                    case_groups = candidates(source, holes, skin)
                group = case_groups[previous["component"]]
            assert list(group.origin_xy) == previous["origin_xy"]
            assert group.offsets_xy[:previous["count"]] == previous["offsets_xy"]
            label, ratios, feasible = diagnostic_labels(source, group)
            start, end = previous["start"], previous["start"] + previous["count"]
            assert np.array_equal(group.inputs[:previous["count"]], old_inputs[start:end])
            assert np.array_equal(label[:previous["count"]], old_costs[start:end])
            eligible = np.zeros(len(label), bool)
            eligible[feasible] = True
            if previous["split"] == "val":
                expected = val_records[(row["id"], previous["radius"])][previous["component"]]
                assert group.offsets_xy == expected["offsets_xy"]
                assert np.array_equal(label, np.asarray(expected["target_costs"], np.float32))
                assert ratios == expected["gradient_energy_ratios"] and feasible == expected["feasible_candidates"]
                verified += len(label)
            stream.write(np.ascontiguousarray(group.inputs).tobytes())
            costs.append(label)
            texture.append(eligible)
            records.append({**previous, "start": count, "count": len(label), "offsets_xy": group.offsets_xy,
                            "boundary_choice": int(group.boundary_scores.argmin()), "texture_feasible_candidates": int(eligible.sum())})
            count += len(label)
            if (index + 1) % 192 == 0:
                print(json.dumps({"groups": index + 1, "candidates": count, "bytes": stream.tell()}), flush=True)
    np.save(OUTPUT / "costs.npy", np.concatenate(costs), allow_pickle=False)
    np.save(OUTPUT / "texture.npy", np.concatenate(texture), allow_pickle=False)
    assert verified == dense_summary["candidate_count"] == 109438
    train = {r["subject_id"] for r in records if r["split"] == "train"}
    val = {r["subject_id"] for r in records if r["split"] == "val"}
    assert len(train) == 512 and len(val) == 32 and not train & val
    licenses = []
    for item in source_manifest["license_files"]:
        source = local_path(DATA, item["path"])
        assert digest(source) == item["sha256"]
        shutil.copyfile(source, OUTPUT / source.name)
        licenses.append({"path": source.name, "sha256": digest(OUTPUT / source.name)})
    manifest = {"plan_sha256": digest(PLAN), "inputs_shape": [count, 9, 48, 48], "inputs_dtype": "uint8",
                "inputs_sha256": digest(OUTPUT / "inputs.bin"), "costs_sha256": digest(OUTPUT / "costs.npy"),
                "texture_sha256": digest(OUTPUT / "texture.npy"), "groups": records, "validation_cases": old["validation_cases"],
                "rejected_training_groups": old["rejected_training_groups"], "train_groups": 3069, "train_subjects": 512,
                "validation_subjects": 32, "validation_candidates_verified": verified, "dataset": source_manifest["dataset"],
                "license_files": licenses, "legacy_inputs_and_costs_exact": True, "reserved_test_images_opened": False}
    (OUTPUT / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps({"manifest_sha256": digest(OUTPUT / "manifest.json"), "candidates": count, "bytes": (OUTPUT / "inputs.bin").stat().st_size}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "run"))
    prepare() if parser.parse_args().action == "prepare" else run()
