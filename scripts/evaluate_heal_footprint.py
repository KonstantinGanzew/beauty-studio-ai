"""Evaluate native edit localization with source-only masks and fixed sparse SCIN drafts."""
import argparse
import json
from pathlib import Path
import socket
import time

import cv2
import numpy as np
from PIL import Image

from beautystudio.engines import SkinEngine
from beautystudio.faces import FaceEngine
from beautystudio.model_store import ROOT, digest
from training.data import local_path, read_rgb
from training.partial_skin import validate_groups
from training.pixelmaster_candidate import CATALOG_SHA256, PixelMasterCandidate, compose
from training.retouch_footprint import aggregate, footprint, native_window

PLAN = ROOT / "data/examples/heal-footprint-plan-v1.json"
MANIFEST = ROOT / "data/local/scin-partial-training-v2/manifest.json"
MANIFEST_SHA = "e508a007253c0c7827b1206efa2e2e7ebfd9c6fa99b226797db1da6889aa4354"
OUTPUT = ROOT / ".artifacts/heal-footprint-v1"
BODY = {"scin-0001", "scin-0007", "scin-0020", "scin-0022", "scin-0024"}


def prepare():
    if digest(MANIFEST) != MANIFEST_SHA:
        raise ValueError("Fixed sparse manifest changed.")
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    validate_groups(manifest["samples"])
    if len(manifest["samples"]) != 20 or manifest["expert_verified"]:
        raise ValueError("Expected the twenty existing nonexpert drafts.")
    rows = []
    for row in sorted(manifest["samples"], key=lambda row: row["id"]):
        for path, checksum in ((ROOT / row["source_image"], row["source_image_sha256"]),
                               (local_path(MANIFEST.parent, row["image"]), row["image_sha256"]),
                               (local_path(MANIFEST.parent, row["labels"]), row["labels_sha256"])):
            if digest(path) != checksum:
                raise ValueError("Source image, native crop or existing draft changed.")
        rows.append({**row, "region_scope": "body" if row["source_id"] in BODY else "face-fragment"})
    code = ["scripts/evaluate_heal_footprint.py", "training/retouch_footprint.py", "training/pixelmaster_candidate.py",
            "beautystudio/engines.py", "beautystudio/faces.py", "beautystudio/imaging.py", "beautystudio/model_store.py"]
    plan = {"protocol": "native-heal-edit-footprint-v1", "manifest": MANIFEST.relative_to(ROOT).as_posix(),
            "manifest_sha256": MANIFEST_SHA, "catalog_sha256": CATALOG_SHA256,
            "base_model_manifest_sha256": digest(ROOT / "models/manifest.json"),
            "model": "blemish", "device": "dml", "context_sizes": [384, 1024],
            "mask_variants": ["unrestricted", "face", "both"], "skin_threshold": .6, "feature_margin": .015,
            "label_crop_size": 384, "thresholds_rgb8": [1, 3, 8], "primary_threshold_rgb8": 3,
            "geometry": "Native pixels, no resize. Square centered on fixed annotated crop; reflected RGB outside source, zero mask padding.",
            "masking": "Source-only MediaPipe confidence, thresholded at 0.6 but kept soft above threshold; geometric facial protection plus 2px dilation of exact-black pixels. Unrestricted diagnostic omits semantic skin restriction only.",
            "composition": "Network endpoint applied once at strength 1 within mask>0; no multiplication by soft mask a second time.",
            "scope": "All twenty old drafts; fifteen face fragments and five body regions, grouped by source appearance before outputs. Facial model applied to body is explicitly out-of-domain.",
            "gates": {"candidate_center_changed_fraction_min": .7, "retained_changed_fraction_max": .02,
                      "each_crop_retained_changed_fraction_max": .05, "outside_support_max_rgb8": 0},
            "limitations": ["Edit activity is not proof of correct lesion restoration or pore preservation.",
                            "Labels are sparse nonexpert drafts; unknown excluded from candidate/retain denominators.",
                            "Clinical/redacted/partial views differ from full-head Beauty portraits and model training ROI.",
                            "Reused development cases, not independent identities or unseen holdout.",
                            "No current training or threshold tuning; body results do not qualify a face model for body retouch."],
            "dataset": manifest["dataset"], "license_file": manifest["license_file"], "license_sha256": manifest["license_sha256"],
            "samples": rows, "code_sha256": {path: digest(ROOT / path) for path in code},
            "expert_verified": False, "production_enabled": False, "reserved_test_images_opened": False}
    if PLAN.exists():
        if json.loads(PLAN.read_text(encoding="utf-8")) != plan:
            raise ValueError("Existing plan differs; create a separately versioned protocol.")
    else:
        with PLAN.open("x", encoding="utf-8") as stream:
            json.dump(plan, stream, indent=2)
    print(json.dumps({"plan_sha256": digest(PLAN), "cases": 20, "inferences": 120}))


def checked_plan():
    plan = json.loads(PLAN.read_text(encoding="utf-8"))
    for path, checksum in plan["code_sha256"].items():
        if digest(ROOT / path) != checksum:
            raise ValueError("Frozen processing source changed.")
    if (digest(ROOT / plan["manifest"]) != plan["manifest_sha256"]
            or digest(ROOT / "data/examples/pixelmaster-assets-v1.json") != plan["catalog_sha256"]
            or digest(ROOT / "models/manifest.json") != plan["base_model_manifest_sha256"]):
        raise ValueError("Fixed dataset or model metadata changed.")
    validate_groups(plan["samples"])
    license_path = local_path((ROOT / plan["manifest"]).parent, plan["license_file"])
    if digest(license_path) != plan["license_sha256"]:
        raise ValueError("SCIN license changed.")
    return plan


def source_masks(rgb, skin, faces, plan):
    face = skin.predict(rgb, "face")
    both = skin.predict(rgb, "both")
    features = faces.protect(rgb, plan["feature_margin"])
    black = cv2.dilate(np.all(rgb == 0, axis=2).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    protected = (features.mask > 0) | black
    values = {"unrestricted": np.ones(rgb.shape[:2], np.float32), "face": face.copy(), "both": both.copy()}
    for name, value in values.items():
        value[protected] = 0
        if name != "unrestricted":
            value[value < plan["skin_threshold"]] = 0
        if value.dtype != np.float32 or not np.isfinite(value).all() or value.min() < 0 or value.max() > 1:
            raise ValueError("Invalid source-only neural skin confidence.")
    return values, protected, {"accepted_faces": features.accepted, "rejected_faces": features.rejected,
                               "feature_search_windows": features.search_windows, "black_protection_pixels": int(black.sum())}


def context_inputs(rgb, mask, row, size):
    offset = (size - row["size"]) // 2
    origin = [int(value) - offset for value in row["origin_xy"]]
    return (native_window(rgb, origin, size, True).astype(np.float32) / 255,
            native_window(mask, origin, size), offset)


def cohorts(rows):
    groups = {"all": rows}
    for split in ("train", "validation"):
        groups[split] = [row for row in rows if row["split"] == split]
        for region in ("face-fragment", "body"):
            groups[split + "-" + region] = [row for row in rows if row["split"] == split and row["region_scope"] == region]
    return {key: aggregate([row["metrics"] for row in values]) for key, values in groups.items() if values}


def run(output):
    plan = checked_plan()
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    report = {"protocol": plan["protocol"], "plan_sha256": digest(PLAN), "completed": False,
              "production_enabled": False, "restoration_quality_established": False, "expert_verified": False,
              "reserved_test_images_opened": False, "output": str(output), "samples": [], "rows": [],
              "network_attempts": [], "network_scope": "Python socket.connect intercepted; native runtime not instrumented",
              "limitations": plan["limitations"]}
    connect = socket.socket.connect
    def deny_network(instance, address):
        report["network_attempts"].append(str(address[0]))
        raise RuntimeError("Network disabled during local evaluation")
    socket.socket.connect = deny_network
    skin, faces, candidate = SkinEngine(), FaceEngine(), None
    try:
        candidate = PixelMasterCandidate("blemish", plan["device"], profile_prefix=output / "onnx")
        for index, row in enumerate(plan["samples"]):
            started = time.perf_counter()
            base = (ROOT / plan["manifest"]).parent
            for path, checksum in ((ROOT / row["source_image"], row["source_image_sha256"]),
                                   (local_path(base, row["image"]), row["image_sha256"]),
                                   (local_path(base, row["labels"]), row["labels_sha256"])):
                if digest(path) != checksum:
                    raise ValueError("Source crop or labels changed.")
            rgb = read_rgb(ROOT / row["source_image"])
            crop = read_rgb(local_path(base, row["image"]))
            if not np.array_equal(native_window(rgb, row["origin_xy"], 384), crop):
                raise ValueError("Native labelled crop no longer matches source coordinates.")
            values, protected, mask_metadata = source_masks(rgb, skin, faces, plan)
            folder = output / row["id"]
            folder.mkdir()
            np.savez_compressed(folder / "source-masks.npz", protected=protected, **values)
            Image.fromarray(crop).save(folder / "input.png")
            # Sparse labels are read for measurements only, after source-only masks are built.
            labels = np.asarray(Image.open(local_path(base, row["labels"])))
            for size in plan["context_sizes"]:
                for mask_name in plan["mask_variants"]:
                    inputs, mask, offset = context_inputs(rgb, values[mask_name], row, size)
                    raw = candidate.predict(inputs, mask)[offset:offset + 384, offset:offset + 384].copy()
                    support = mask[offset:offset + 384, offset:offset + 384] > 0
                    result = compose(crop, raw, support)
                    tag = f"{mask_name}-{size}"
                    np.save(folder / (tag + ".npy"), raw, allow_pickle=False)
                    Image.fromarray(result).save(folder / (tag + ".png"))
                    metrics = footprint(crop, result, labels, support, tuple(plan["thresholds_rgb8"]))
                    report["rows"].append({"id": row["id"], "split": row["split"], "region_scope": row["region_scope"],
                                           "context": size, "mask": mask_name, "metrics": metrics,
                                           "raw_sha256": digest(folder / (tag + ".npy")), "result_sha256": digest(folder / (tag + ".png"))})
            report["samples"].append({"id": row["id"], "source_size": [rgb.shape[1], rgb.shape[0]],
                                       "mask_sha256": digest(folder / "source-masks.npz"), **mask_metadata,
                                       "seconds": time.perf_counter() - started})
            (output / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
            print(json.dumps({"processed": index + 1, "id": row["id"], "seconds": report["samples"][-1]["seconds"],
                              "faces": mask_metadata["accepted_faces"]}), flush=True)
        report["variants"] = []
        for size in plan["context_sizes"]:
            for mask_name in plan["mask_variants"]:
                rows = [row for row in report["rows"] if row["context"] == size and row["mask"] == mask_name]
                report["variants"].append({"context": size, "mask": mask_name, "cohorts": cohorts(rows)})
        report["actual_device"], report["fallback"] = candidate.device, candidate.fallback
        candidate.close()
        report["profiles"] = [{"path": Path(path).name, "sha256": digest(Path(path))} for path in candidate.profile_paths]
        candidate = None
        report["completed"] = True
        (output / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    finally:
        if candidate is not None:
            candidate.close()
        skin.close()
        faces.close()
        socket.socket.connect = connect
    print(json.dumps({"completed": True, "inferences": len(report["rows"]), "report_sha256": digest(output / "report.json")}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "run"))
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    prepare() if args.action == "prepare" else run(args.output)
