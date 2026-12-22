"""Measure semantic tooth masks against licensed, subject-disjoint real annotations."""
import argparse
import hashlib
import json
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from beautystudio.face_parser import FaceParser
from beautystudio.model_store import digest
from beautystudio.teeth import TeethEngine
from training.data import local_path


def metrics(predicted, labels):
    actual = labels == 8
    tp = int((predicted & actual).sum())
    fp = int((predicted & ~actual).sum())
    fn = int((~predicted & actual).sum())
    return {"tp": tp, "fp": fp, "fn": fn, "iou": tp / max(1, tp + fp + fn),
            "precision": tp / max(1, tp + fp), "recall": tp / max(1, tp + fn),
            "lip_false_pixels": int((predicted & (labels == 7)).sum()),
            "skin_false_pixels": int((predicted & (labels == 2)).sum()),
            "eye_false_pixels": int((predicted & ((labels == 5) | (labels == 6))).sum())}


def summarize(rows, threshold):
    records = [row["thresholds"][str(threshold)] for row in rows]
    tp, fp, fn = (sum(record[key] for record in records) for key in ("tp", "fp", "fn"))
    return {"threshold": threshold, "tp": tp, "fp": fp, "fn": fn,
            "micro_precision": tp / max(1, tp + fp), "micro_recall": tp / max(1, tp + fn),
            "micro_iou": tp / max(1, tp + fp + fn),
            "positive_mean_iou": float(np.mean([record["iou"] for row, record in zip(rows, records, strict=True)
                                                if row["kind"] == "positive"])),
            "negative_images_with_false_mask": sum(row["kind"] == "negative" and record["fp"] > 0
                                                   for row, record in zip(rows, records, strict=True)),
            "lip_false_pixels": sum(record["lip_false_pixels"] for record in records),
            "skin_false_pixels": sum(record["skin_false_pixels"] for record in records),
            "eye_false_pixels": sum(record["eye_false_pixels"] for record in records)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split", choices=["val", "test"], default="val")
    parser.add_argument("--threshold", type=float, default=.9)
    parser.add_argument("--erosion", type=int, default=2)
    parser.add_argument("--context", choices=["face", "image"], default="face")
    parser.add_argument("--device", choices=["auto", "cpu"], default="auto")
    parser.add_argument("--max-images", type=int, default=32)
    args = parser.parse_args()
    if not .5 <= args.threshold <= .999 or not 0 <= args.max_images <= 100:
        raise ValueError("Invalid threshold or image limit.")
    raw_manifest = args.manifest.read_bytes()
    data = json.loads(raw_manifest.decode("utf-8"))
    selected = [row for row in data["samples"] if row["split"] == args.split]
    quota_key = "validation_per_class" if args.split == "val" else "test_per_class"
    quota = data["protocol"][quota_key]
    if (len(selected) != quota * 2 or len({row["subject_id"] for row in data["samples"]}) != len(data["samples"])
            or any(sum(row["kind"] == kind for row in selected) != quota for kind in ("positive", "negative"))):
        raise ValueError("Selected split is incomplete or subject IDs repeat.")
    if args.output.exists() and any(args.output.iterdir()):
        raise ValueError("Evaluation output must be new or empty.")
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "manifest-snapshot.json").write_bytes(raw_manifest)
    root = args.manifest.resolve().parent
    thresholds = sorted(set([.5, .7, .8, .9, .95, .98, .995, args.threshold])) if args.split == "val" else [args.threshold]
    engine = TeethEngine(FaceParser(args.model_dir, args.device))
    rows = []
    try:
        for index, row in enumerate(selected):
            image_path, label_path = local_path(root, row["image"]), local_path(root, row["annotation"])
            if digest(image_path) != row["image_sha256"] or digest(label_path) != row["annotation_sha256"]:
                raise ValueError("Dataset sample changed.")
            source = np.array(Image.open(image_path))
            labels = np.array(Image.open(label_path))
            started = time.perf_counter()
            prediction = engine.predict(source, args.erosion, context=args.context)
            elapsed = time.perf_counter() - started
            measured = {str(t): metrics(prediction.probability >= t, labels) for t in thresholds}
            record = {"id": row["id"], "kind": row["kind"], "seconds": elapsed, "thresholds": measured,
                      "analysis": prediction.report}
            if index < args.max_images:
                folder = args.output / f"case-{index:03d}"
                folder.mkdir()
                Image.fromarray((prediction.probability >= args.threshold).astype(np.uint8) * 255).save(folder / "predicted.png")
                Image.fromarray((labels == 8).astype(np.uint8) * 255).save(folder / "reference.png")
                Image.fromarray(prediction.protected).save(folder / "protected.png")
                np.savez_compressed(folder / "probability.npz", probability=prediction.probability)
                scale = min(1., 900 / max(source.shape[:2]))
                size = (round(source.shape[1] * scale), round(source.shape[0] * scale))
                rgb = cv2.resize(source, size, interpolation=cv2.INTER_AREA)
                reference = cv2.resize((labels == 8).astype(np.uint8), size, interpolation=cv2.INTER_NEAREST) > 0
                predicted = cv2.resize((prediction.probability >= args.threshold).astype(np.uint8), size,
                                      interpolation=cv2.INTER_NEAREST) > 0
                overlay = rgb.copy()
                overlay[reference & predicted] = [40, 220, 100]
                overlay[predicted & ~reference] = [255, 70, 70]
                overlay[reference & ~predicted] = [80, 140, 255]
                Image.fromarray(overlay).save(folder / "overlay.png")
                Image.fromarray(rgb).save(folder / "source-preview.png")
                record["assets"] = folder.name
            rows.append(record)
            (args.output / "partial.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
            print(json.dumps({"case": index + 1, "kind": row["kind"], "seconds": round(elapsed, 2),
                              **measured[str(args.threshold)]}), flush=True)
        report = {"split": args.split, "samples": len(rows), "manifest_sha256": hashlib.sha256(raw_manifest).hexdigest(),
                  "model_sha256": engine.parser.card["sha256"], "erosion": args.erosion,
                  "context": args.context,
                  "display_threshold": args.threshold, "summary": [summarize(rows, t) for t in thresholds],
                  "per_image": rows, "dataset_attribution": data["dataset"],
                  "limitations": ["Balanced subset, not the full dataset or representative production prevalence.",
                                  "Segmentation quality does not prove natural tooth whitening.",
                                  "Dataset labels are references, not perfectly precise boundaries."]}
        (args.output / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps({"split": args.split, "summary": report["summary"]}))
    finally:
        engine.close()


if __name__ == "__main__":
    main()
