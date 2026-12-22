"""Generate ModelScope hints in a separate bundle; never save or complete annotations."""
import argparse
import json
import shutil
import time
from pathlib import Path

import numpy as np

from beautystudio.model_store import digest

from .annotation import AnnotationStore
from .blemish_candidate import BlemishCandidate
from .data import local_path, read_rgb


def generate(workspace, model_directory, output, device="auto"):
    store = AnnotationStore(workspace)
    if output.exists() and any(output.iterdir()):
        raise ValueError("Proposal output directory must be new or empty.")
    model = BlemishCandidate(model_directory, device)
    output.mkdir(parents=True, exist_ok=True)
    report = {"format_version": 1, "kind": "annotation-proposals", "ground_truth": False,
              "workspace_sha256": digest(workspace), "model": {"id": model.card["model_id"],
              "sha256": model.card["sha256"], "source": model.card["source"],
              "source_revision": model.card["source_revision"]},
              "prediction_protocol": "Full image resized to 768 square; original image remains unchanged.",
              "limitations": model.card["limitations"], "samples": []}
    for row in store.rows.values():
        image = read_rgb(store.image_path(row["id"]))
        started = time.perf_counter()
        probability = model.predict(image)
        elapsed = time.perf_counter() - started
        path = output / (row["id"] + "-probability.npy")
        np.save(path, probability, allow_pickle=False)
        report["samples"].append({key: row[key] for key in ("id", "image_sha256", "width", "height")}
                                 | {"probability": path.name, "probability_sha256": digest(path),
                                    "seconds": elapsed, "maximum_score": float(probability.max()),
                                    "fraction_above_05": float(np.mean(probability >= .5))})
        print(f"Proposal {len(report['samples'])}/{len(store.rows)}: {row['id']}", flush=True)
    report.update(providers=model.session.get_providers(), fallback=model.fallback)
    (output / "manifest.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    shutil.copyfile(model_directory / "model-card.json", output / "model-card.json")
    for name in (store.manifest["dataset"].get("license_file"), "ATTRIBUTION.txt"):
        if name:
            shutil.copyfile(local_path(store.root, name), output / Path(name).name)
    (output / "ADAPTATION.txt").write_text(
        "BEAUTY STUDIO AI: unreviewed ModelScope neural proposals derived from local source images.\n"
        "No source image changes, no completed annotations, no training or clinical assessment.\n"
        "Model predictions include unwanted features; preserve moles and individual characteristics.\n",
        encoding="utf-8")
    return {"images": len(report["samples"]), "providers": report["providers"], "fallback": model.fallback,
            "annotations_written": 0, "ground_truth": False, "manifest": str(output / "manifest.json")}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, default=Path("runs/modelscope-blemish/onnx"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=["auto", "cpu"], default="auto")
    args = parser.parse_args()
    print(json.dumps(generate(args.workspace, args.model_dir, args.output, args.device), indent=2))
