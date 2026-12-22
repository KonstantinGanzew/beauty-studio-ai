"""Reconstruct all native diagnostic outputs and replay eight inputs on fresh CPU sessions."""
from collections import Counter
import json

import numpy as np
from PIL import Image

from beautystudio.model_store import ROOT, digest
from scripts.evaluate_heal_footprint import OUTPUT as NATIVE, PLAN as NATIVE_PLAN, checked_plan, cohorts, context_inputs
from scripts.evaluate_multihead import OUTPUT as MULTI, PLAN as MULTI_PLAN, checked_plan as multi_plan, inputs_for, summary
from scripts.evaluate_multihead_blend import OUTPUT as SOFT, PLAN as SOFT_PLAN, checked_blend_plan
from training.data import local_path, read_rgb
from training.multihead_candidate import MultiheadCandidate
from training.multihead_metrics import localization
from training.pixelmaster_candidate import PixelMasterCandidate
from training.retouch_footprint import native_window


def metrics(source, result, labels, support):
    # Independent pixel arithmetic, without calling the evaluator's footprint().
    differences = np.abs(result.astype(np.int16) - source.astype(np.int16))
    maximum = np.maximum.reduce([differences[..., channel] for channel in range(3)])
    groups = {}
    for name, value in (("candidate", 1), ("retain", 0), ("unknown", 255)):
        selected = labels == value
        count = np.count_nonzero(selected)
        groups[name] = {"pixels": int(count), "inside_support_pixels": int(np.count_nonzero(selected & support)),
                        "mean_abs_rgb8": float(differences[selected].mean()) if count else None,
                        "max_abs_rgb8": int(maximum[selected].max()) if count else None,
                        "changed_pixels": {str(t): int(np.count_nonzero(selected & (maximum >= t))) for t in (1, 3, 8)}}
    return {"outside_support_max_rgb8": int(maximum[~support].max(initial=0)), "groups": groups}


def load_report(folder, plan):
    report = json.loads((folder / "report.json").read_text(encoding="utf-8"))
    assert report["completed"] and report["plan_sha256"] == digest(plan)
    assert not report["production_enabled"] and not report["restoration_quality_established"]
    assert not report.get("network_attempts")
    return report


def verify():
    plan = checked_plan()
    multi_plan()
    checked_blend_plan()
    native, multi, soft = load_report(NATIVE, NATIVE_PLAN), load_report(MULTI, MULTI_PLAN), load_report(SOFT, SOFT_PLAN)
    source_info = {row["id"]: row for row in plan["samples"]}
    masks_info = {row["id"]: row for row in native["samples"]}
    base = (ROOT / plan["manifest"]).parent
    probes = json.loads((ROOT / ".artifacts/multihead-probes-v3/report.json").read_text(encoding="utf-8"))
    assert probes["cpu_dml_rgb_max_abs"] < 1 / 255 and probes["cpu_dml_mask_max_abs"] < 1 / 255
    assert probes["gpu_repeat_max_abs"] == probes["recovery_cpu_max_abs"] == 0
    assert probes["zero_rgb_max_abs"] == probes["zero_masks_max_abs"] == 0
    assert probes["provider_kernel_events"]["DmlExecutionProvider"] > 0
    for key in ("cpu", "dml"):
        assert digest(ROOT / f".artifacts/multihead-probes-v3/{key}.npy") == probes[key + "_sha256"]
    verified, replayed = [], []
    for name, folder, report in (("native", NATIVE, native), ("multihead", MULTI, multi), ("soft", SOFT, soft)):
        candidate = None if name == "soft" else (PixelMasterCandidate("blemish", "cpu") if name == "native" else MultiheadCandidate("cpu"))
        reconstructed = 0
        try:
            for record in report["rows"]:
                row = source_info[record["id"]]
                for path, checksum in ((ROOT / row["source_image"], row["source_image_sha256"]),
                                       (local_path(base, row["image"]), row["image_sha256"]),
                                       (local_path(base, row["labels"]), row["labels_sha256"])):
                    assert digest(path) == checksum
                source = read_rgb(local_path(base, row["image"]))
                full = read_rgb(ROOT / row["source_image"])
                assert np.array_equal(source, native_window(full, row["origin_xy"], 384))
                labels = np.asarray(Image.open(local_path(base, row["labels"])))
                mask_path = NATIVE / row["id"] / "source-masks.npz"
                assert digest(mask_path) == masks_info[row["id"]]["mask_sha256"]
                with np.load(mask_path, allow_pickle=False) as masks:
                    mask = masks[record["mask"]].copy()
                    protected = native_window(masks["protected"], row["origin_xy"], 384)
                support = native_window(mask, row["origin_xy"], 384) > 0
                assert not np.any(support & protected)
                tag = f'{record["mask"]}-{record["context"]}'
                raw_folder = MULTI if name == "soft" else folder
                raw_path = raw_folder / row["id"] / (tag + ".npy")
                raw_record = next(item for item in multi["rows"] if (item["id"], item["mask"]) == (row["id"], record["mask"])) if name == "soft" else record
                assert digest(raw_path) == raw_record["raw_sha256"]
                raw = np.load(raw_path, allow_pickle=False)
                assert raw.dtype == np.float32 and np.isfinite(raw).all()
                modes = ("endpoint", "localized") if name == "multihead" else ("single",)
                for mode in modes:
                    selected = support & (raw[..., 3] >= .5) if mode == "localized" else support
                    expected = source.copy()
                    endpoint = raw[..., :3]
                    if name == "soft":
                        alpha = np.maximum.reduce([np.clip(raw[..., k], 0, 1) for k in (3, 4, 5)])
                        alpha[~support | (alpha <= 1e-4)] = 0
                        original = source.astype(np.float32) / 255
                        expected = np.rint(np.clip(original + (np.clip(endpoint, 0, 1) - original) * alpha[..., None], 0, 1) * 255).astype(np.uint8)
                        expected[alpha == 0] = source[alpha == 0]
                    else:
                        expected[selected] = np.rint(np.clip(endpoint[selected], 0, 1).astype(np.float64) * 255).astype(np.uint8)
                    path = folder / row["id"] / (tag + ("-" + mode if name == "multihead" else "") + ".png")
                    details = record["application"][mode] if name == "multihead" else record
                    assert digest(path) == details["result_sha256"]
                    saved = read_rgb(path)
                    assert np.array_equal(expected, saved) and np.array_equal(saved[protected], source[protected])
                    assert metrics(source, saved, labels, selected) == details["metrics"]
                    reconstructed += 1
                if name == "multihead":
                    for head, channel in (("combined", 3), ("acne", 4), ("spot", 5)):
                        assert localization(raw[..., channel], labels, .5) == record["localization"][head]
                if name == "soft":
                    assert record["alpha_mean_by_group"] == {
                        key: float(alpha[labels == value].mean()) if (labels == value).any() else None
                        for key, value in (("candidate", 1), ("retain", 0), ("unknown", 255))}
                replay = row["source_id"] in ("scin-0008", "scin-0022") and (
                    (name == "native" and record["mask"] == "both") or
                    (name == "multihead" and record["mask"] in ("unrestricted", "both")))
                if replay:
                    inputs, input_mask, offset = (context_inputs if name == "native" else inputs_for)(full, mask, row, record["context"])
                    prediction = candidate.predict(inputs, input_mask) if name == "native" else candidate.predict_all(inputs, input_mask)
                    predicted = prediction[offset:offset + 384, offset:offset + 384]
                    difference = float(np.abs(raw - predicted).max())
                    assert difference <= 1 / 255
                    replayed.append({"model": name, "id": row["id"], "context": record["context"], "mask": record["mask"],
                                     "cpu_dml_max_abs": difference})
                    print(json.dumps({"cpu_replay": replayed[-1]}), flush=True)
        finally:
            if candidate is not None:
                candidate.close()
        for variant in report["variants"]:
            selected = [row for row in report["rows"] if row["context"] == variant["context"] and row["mask"] == variant["mask"]]
            assert (summary(selected) if name == "multihead" else cohorts(selected)) == variant["cohorts"]
        providers = Counter()
        for profile in report.get("profiles", []):
            path = folder / profile["path"]
            assert digest(path) == profile["sha256"]
            for event in json.loads(path.read_text(encoding="utf-8")):
                provider = event.get("args", {}).get("provider")
                if provider:
                    providers[provider] += 1
        if name != "soft":
            assert providers["DmlExecutionProvider"] and report["actual_device"] == "dml" and not report["fallback"]
        verified.append({"experiment": name, "report_sha256": digest(folder / "report.json"),
                         "reconstructed_exactly": reconstructed, "all_metrics_recomputed_exactly": True,
                         "provider_kernel_events": dict(providers), "variants": report["variants"]})
    assert sum(item["reconstructed_exactly"] for item in verified) == 300 and len(replayed) == 8
    result = {"completed": True, "experiments": verified, "cpu_replays": replayed, "multihead_probe": probes,
              "source_cases": 20, "neural_inferences": 180, "compositions": 300,
              "reserved_test_images_opened": False, "expert_verified": False, "production_enabled": False,
              "professional_quality_verified": False, "code_sha256": digest(ROOT / "scripts/verify_heal_native.py"),
              "plan_sha256": {"native": digest(NATIVE_PLAN), "multihead": digest(MULTI_PLAN), "soft": digest(SOFT_PLAN)},
              "limitations": plan["limitations"]}
    destination = ROOT / "docs/results/heal-native-verification-v1.json"
    with destination.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2)
    print(json.dumps({"completed": True, "reconstructed": 300, "cpu_replays": 8, "summary_sha256": digest(destination)}))


if __name__ == "__main__":
    verify()
