"""Local COCO polygons to explicit defect/protected annotations. No cloud API."""
import csv
import json
from collections import defaultdict

import numpy as np
from PIL import Image, ImageDraw

from .data import local_path, read_rgb, validate_manifest


def import_coco(args):
    coco = json.loads(args.coco.read_text(encoding="utf-8-sig"))
    provenance = json.loads(args.provenance.read_text(encoding="utf-8-sig"))
    with args.groups.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    groups = {row["file_name"]: row for row in rows}
    if len(groups) != len(rows):
        raise ValueError("Duplicate file_name in reviewed groups CSV.")
    defects, protected = set(args.defect_classes), set(args.protected_classes)
    categories = {item["id"]: item["name"] for item in coco["categories"]}
    names = set(categories.values())
    if defects & protected or names != defects | protected:
        raise ValueError(f"Every COCO class must have one explicit role. Found: {sorted(names)}")
    if args.output.exists() and any(args.output.iterdir()):
        raise ValueError("Import directory must be new or empty.")
    if set(groups) != {image["file_name"] for image in coco["images"]}:
        raise ValueError("Group CSV must cover every COCO image exactly once.")
    grouped = defaultdict(list)
    image_ids = {image["id"] for image in coco["images"]}
    if len(image_ids) != len(coco["images"]):
        raise ValueError("Duplicate image IDs in COCO annotations.")
    for annotation in coco["annotations"]:
        if annotation["image_id"] not in image_ids or annotation["category_id"] not in categories:
            raise ValueError("COCO annotation refers to an unknown image or category.")
        grouped[annotation["image_id"]].append(annotation)
    args.output.mkdir(parents=True, exist_ok=True)
    samples = []
    for index, info in enumerate(coco["images"]):
        image = read_rgb(local_path(args.images, info["file_name"]))
        height, width = image.shape[:2]
        if (height, width) != (info["height"], info["width"]):
            raise ValueError(f"COCO image size mismatch: {info['file_name']}")
        defect_mask, protected_mask = (Image.new("L", (width, height)) for _ in range(2))
        for annotation in grouped[info["id"]]:
            segments = annotation.get("segmentation")
            if annotation.get("iscrowd", 0) or not isinstance(segments, list) or not segments:
                raise ValueError("Only polygon annotations are supported; RLE/boxes are not pixel masks.")
            name = categories[annotation["category_id"]]
            canvas = defect_mask if name in defects else protected_mask
            for polygon in segments:
                coordinates = np.asarray(polygon, dtype=float)
                if coordinates.ndim != 1 or len(coordinates) < 6 or len(coordinates) % 2:
                    raise ValueError("Invalid COCO polygon.")
                points = coordinates.reshape(-1, 2)
                if not np.isfinite(points).all() or (points < 0).any() or (points > [width, height]).any():
                    raise ValueError("COCO polygon coordinates are non-finite or out of bounds.")
                ImageDraw.Draw(canvas).polygon([tuple(point) for point in points], fill=255)
        # A conflicting annotation is a data error, not permission to erase a mole.
        if (np.array(defect_mask).astype(bool) & np.array(protected_mask).astype(bool)).any():
            raise ValueError(f"Defect/protected polygon overlap: {info['file_name']}")
        sample_id = f"sample-{index:06d}"
        Image.fromarray(image).save(args.output / f"{sample_id}.png")
        defect_mask.save(args.output / f"{sample_id}-defect.png")
        protected_mask.save(args.output / f"{sample_id}-protected.png")
        grouping = groups[info["file_name"]]
        samples.append({"id": sample_id, "image": f"{sample_id}.png",
                        "defect_mask": f"{sample_id}-defect.png", "protected_mask": f"{sample_id}-protected.png",
                        "subject_id": grouping["subject_id"], "session_id": grouping["session_id"],
                        "split": grouping["split"], "annotation_kind": "human",
                        "source_file": info["file_name"]})
    destination = args.output / "manifest.json"
    destination.write_text(json.dumps({"format_version": 1, "dataset": provenance, "samples": samples},
                                     indent=2, ensure_ascii=False), encoding="utf-8")
    _, report = validate_manifest(destination)
    print(json.dumps({"manifest": str(destination), "samples": report["samples"]}))
