"""Deduplicate repeated donor features with full byte-for-byte reconstruction verification."""
import argparse
import hashlib
import json
import time

import numpy as np

from beautystudio.model_store import ROOT, digest
from scripts.prepare_dense_training import OUTPUT as SOURCE, PLAN as SOURCE_PLAN, checked as source_checked
from training.compact_donors import CompactDonors, decode, encode
from training.dense_ranking import sample_candidates

PLAN = ROOT / "data/examples/native-dense-compact-plan-v1.json"
OUTPUT = ROOT / "data/local/native-dense-compact-v1"


def prepare():
    source_checked()
    manifest = json.loads((SOURCE / "manifest.json").read_text(encoding="utf-8"))
    plan = {"protocol": "native-dense-compact-v1", "source_plan_sha256": digest(SOURCE_PLAN),
            "source_manifest_sha256": digest(SOURCE / "manifest.json"), "source_inputs_sha256": manifest["inputs_sha256"],
            "format": "One uint8 9x48x48 base per group; donor RGB only inside support; donor-known mask packed losslessly at one bit per pixel. All other repeated features restored from the group base.",
            "verification": "Hash all original inputs in original order while reading; encode/decode every candidate and require exact equality of every uint8 channel. Verify global reader indexing and one matched 16-group sample batch.",
            "labels": "Existing cost and texture labels remain in the original cache, unchanged.",
            "code_sha256": {name: digest(ROOT / name) for name in ("scripts/prepare_compact_donors.py", "training/compact_donors.py")},
            "quality_change": False, "new_model": False, "reserved_test_images_opened": False}
    with PLAN.open("x", encoding="utf-8") as stream:
        json.dump(plan, stream, indent=2)
    print(json.dumps({"plan_sha256": digest(PLAN)}))


def checked():
    source_checked()
    plan = json.loads(PLAN.read_text(encoding="utf-8"))
    assert digest(SOURCE_PLAN) == plan["source_plan_sha256"] and digest(SOURCE / "manifest.json") == plan["source_manifest_sha256"]
    for path, checksum in plan["code_sha256"].items():
        assert digest(ROOT / path) == checksum
    return plan, json.loads((SOURCE / "manifest.json").read_text(encoding="utf-8"))


def run():
    plan, source = checked()
    OUTPUT.mkdir(exist_ok=False)
    data = np.memmap(SOURCE / "inputs.bin", mode="r", dtype=np.uint8, shape=tuple(source["inputs_shape"]))
    records, count, pixels_start = [], 0, 0
    original_hash = hashlib.sha256()
    started = time.monotonic()
    with (OUTPUT / "bases.bin").open("xb") as bases, (OUTPUT / "pixels.bin").open("xb") as pixels_file, (OUTPUT / "known.bin").open("xb") as known_file:
        for i, group in enumerate(source["groups"]):
            assert group["start"] == count
            inputs = np.array(data[count:count + group["count"]])
            original_hash.update(inputs.tobytes())
            base, pixels, known = encode(inputs)
            assert np.array_equal(decode(base, pixels, known), inputs)
            bases.write(base.tobytes())
            pixels_file.write(pixels.tobytes())
            known_file.write(known.tobytes())
            records.append({"start": count, "count": len(inputs), "pixels_start": pixels_start, "support_pixels": pixels.shape[2]})
            count += len(inputs)
            pixels_start += pixels.size
            if (i + 1) % 384 == 0:
                print(json.dumps({"groups": i + 1, "candidates_exact": count, "seconds": time.monotonic() - started}), flush=True)
    assert count == len(data) and original_hash.hexdigest() == plan["source_inputs_sha256"]
    manifest = {"plan_sha256": digest(PLAN), "source_manifest_sha256": plan["source_manifest_sha256"],
                "source_inputs_sha256": original_hash.hexdigest(), "inputs_shape": source["inputs_shape"], "groups": records,
                "all_candidate_bytes_exact": True, "candidates_verified": count, "original_bytes": (SOURCE / "inputs.bin").stat().st_size}
    for name in ("bases", "pixels", "known"):
        manifest[name + "_sha256"] = digest(OUTPUT / (name + ".bin"))
    manifest["compact_payload_bytes"] = sum((OUTPUT / (name + ".bin")).stat().st_size for name in ("bases", "pixels", "known"))
    (OUTPUT / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    started_load = time.perf_counter()
    reader = CompactDonors(OUTPUT)
    load_seconds = time.perf_counter() - started_load
    costs = np.load(SOURCE / "costs.npy", mmap_mode="r", allow_pickle=False)
    feasible = np.load(SOURCE / "texture.npy", mmap_mode="r", allow_pickle=False)
    rng = np.random.default_rng(907)
    train = [g for g in source["groups"] if g["split"] == "train"]
    indices = []
    for _ in range(16):
        group = train[int(rng.integers(len(train)))]
        start, end = group["start"], group["start"] + group["count"]
        indices.extend((start + sample_candidates(costs[start:end], feasible[start:end], rng)).tolist())
    benchmark = {"load_and_verify_compact_seconds": load_seconds, "samples": len(indices),
                 "note": "One matched sample batch, not a cold-cache or end-to-end training benchmark. Full candidate equality checked separately."}
    start = time.perf_counter()
    expected = np.array(data[indices])
    benchmark["memmap_seconds"] = time.perf_counter() - start
    start = time.perf_counter()
    actual = reader[np.asarray(indices)]
    benchmark["compact_seconds"] = time.perf_counter() - start
    assert np.array_equal(actual, expected)
    benchmark["batch_exact"] = True
    (OUTPUT / "benchmark.json").write_text(json.dumps(benchmark, indent=2), encoding="utf-8")
    print(json.dumps({"completed": True, "manifest_sha256": digest(OUTPUT / "manifest.json"),
                      "candidates_exact": count, "original_bytes": manifest["original_bytes"],
                      "compact_payload_bytes": manifest["compact_payload_bytes"], "benchmark": benchmark}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "run"))
    prepare() if parser.parse_args().action == "prepare" else run()
