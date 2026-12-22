"""Acquire a reproducible subject-disjoint teeth evaluation subset from official public archives."""
import argparse
import csv
import hashlib
import io
import json
import re
import zlib
from collections import Counter, defaultdict
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
from PIL import Image

from beautystudio.model_store import digest
from .remote_zip import RemoteZipReader

BASE = "https://rndml-team-cv.obs.ru-moscow-1.hc.sbercloud.ru/datasets/easyportrait/v2/"
META_SHA256 = "a90a38545480ada30660ef386634d72c1006bca1c9e34bdd534f83f39d4d5aa5"
REVISION = "1b3d3e508813f57f585bd8943b4af9d61268d359"


def write_manifest(path, manifest):
    temporary = path.with_suffix('.json.part')
    temporary.write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    temporary.replace(path)


def acquire(output, validation_per_class=16, test_per_class=32):
    if not 1 <= validation_per_class <= 100 or not 1 <= test_per_class <= 100:
        raise ValueError("Per-class quotas must be between 1 and 100.")
    output.mkdir(parents=True, exist_ok=True)
    metadata = output / "meta.zip"
    if not metadata.exists():
        with urlopen(BASE + "meta.zip", timeout=60) as response:
            data = response.read(8 * 1024 * 1024)
        if hashlib.sha256(data).hexdigest() != META_SHA256:
            raise ValueError("Official metadata changed; review its revision before acquiring data.")
        metadata.write_bytes(data)
    if digest(metadata) != META_SHA256:
        raise ValueError("Metadata checksum mismatch.")
    with ZipFile(metadata) as archive:
        rows = list(csv.DictReader(io.StringIO(archive.read("meta.tsv").decode("utf-8-sig"))))
    groups = defaultdict(set)
    for row in rows:
        if not re.fullmatch(r"[a-f0-9-]{36}", row["image_name"]) or row["set"] not in ("train", "val", "test"):
            raise ValueError("Unexpected official metadata schema.")
        groups[row["user_id"]].add(row["set"])
    if any(len(splits) != 1 for splits in groups.values()):
        raise ValueError("Official subject IDs overlap splits; do not claim independent validation.")
    for name in ("en_us.pdf", "ru.pdf"):
        path = output / name
        if not path.exists():
            with urlopen(f"https://raw.githubusercontent.com/hukenovs/easyportrait/{REVISION}/license/{name}", timeout=45) as response:
                path.write_bytes(response.read(1024 * 1024))
    attribution = {"dataset": "EasyPortrait v2", "authors": "Alexander Kapitanov, Karina Kvanchiani and contributors",
                   "source": "https://github.com/hukenovs/easyportrait", "revision": REVISION,
                   "license": "Public license with attribution and conditions reserved (custom; not standard CC BY-SA)",
                   "changes": "Selected evaluation subset; original image and annotation bytes are unchanged.",
                   "purpose": "Local evaluation of teeth segmentation; no training on validation or test."}
    (output / "ATTRIBUTION.json").write_text(json.dumps(attribution, indent=2), encoding="utf-8")
    manifest = {"format_version": 1, "dataset": attribution, "metadata_sha256": META_SHA256,
                "protocol": {"name": "teeth-evaluation-v1", "validation_per_class": validation_per_class,
                             "test_per_class": test_per_class, "positive_min_pixels": 64,
                             "order": "SHA256 of beauty-teeth-eval-v1: + image UUID; one frame per subject",
                             "groups_checked_across_full_metadata": len(groups)}, "samples": [], "complete": False}
    checkpoint = output / "manifest.json"
    if checkpoint.exists():
        previous = json.loads(checkpoint.read_text())
        if previous["protocol"] != manifest["protocol"] or previous["metadata_sha256"] != META_SHA256:
            raise ValueError("Use a separate folder for a different evaluation protocol.")
    selected_subjects = set()
    with RemoteZipReader(BASE + "annotations.zip") as remote_masks, ZipFile(remote_masks) as masks:
        for split, quota in (("val", validation_per_class), ("test", test_per_class)):
            candidates = sorted((row for row in rows if row["set"] == split),
                                key=lambda row: hashlib.sha256(("beauty-teeth-eval-v1:" + row["image_name"]).encode()).hexdigest())
            counts = Counter()
            with RemoteZipReader(BASE + f"{split}.zip") as remote_images, ZipFile(remote_images) as images:
                for row in candidates:
                    if min(counts["positive"], counts["negative"]) >= quota:
                        break
                    if row["user_id"] in selected_subjects:
                        continue
                    name = row["image_name"]
                    mask_name = f"annotations/{split}/{name}.png"
                    mask_bytes = masks.read(mask_name)  # ZipFile verifies each member CRC.
                    label = np.array(Image.open(io.BytesIO(mask_bytes)))
                    if label.ndim != 2 or label.dtype != np.uint8 or label.max() > 8:
                        raise ValueError("Invalid annotation class map.")
                    tooth_pixels = int((label == 8).sum())
                    if 0 < tooth_pixels < 64:
                        continue
                    kind = "positive" if tooth_pixels >= 64 else "negative"
                    if counts[kind] >= quota:
                        continue
                    image_name = f"images/{split}/{name}.jpg"
                    info = images.getinfo(image_name)
                    image_path, mask_path = output / image_name, output / mask_name
                    image_path.parent.mkdir(parents=True, exist_ok=True)
                    mask_path.parent.mkdir(parents=True, exist_ok=True)
                    if not image_path.exists():
                        data = images.read(info)
                        temporary = image_path.with_suffix(".part")
                        temporary.write_bytes(data)
                        temporary.replace(image_path)
                    image_bytes = image_path.read_bytes()
                    if len(image_bytes) != info.file_size or zlib.crc32(image_bytes) != info.CRC:
                        raise ValueError("Existing image does not match the official ZIP member.")
                    with Image.open(io.BytesIO(image_bytes)) as image:
                        if image.mode != "RGB" or image.getexif().get(274, 1) != 1 or image.size[::-1] != label.shape:
                            raise ValueError("Image/label geometry or orientation mismatch.")
                    mask_path.write_bytes(mask_bytes)
                    selected_subjects.add(row["user_id"])
                    counts[kind] += 1
                    manifest["samples"].append({"id": name, "subject_id": row["user_id"], "split": split,
                                                "kind": kind, "image": image_name, "annotation": mask_name,
                                                "teeth_pixels": tooth_pixels, "width": label.shape[1], "height": label.shape[0],
                                                "image_sha256": digest(image_path), "annotation_sha256": digest(mask_path)})
                    write_manifest(checkpoint, manifest)
                    if sum(counts.values()) % 4 == 0:
                        print(json.dumps({"split": split, "selected": dict(counts)}), flush=True)
                if counts["positive"] != quota or counts["negative"] != quota:
                    raise ValueError("Could not fill evaluation quotas without subject reuse.")
                manifest.setdefault("archives", {})[f"{split}.zip"] = {"etag": remote_images.etag, "bytes": remote_images.size,
                                                                         "transferred_bytes": remote_images.transferred_bytes}
        manifest["archives"]["annotations.zip"] = {"etag": remote_masks.etag, "bytes": remote_masks.size,
                                                    "transferred_bytes": remote_masks.transferred_bytes}
    manifest["complete"] = True
    write_manifest(checkpoint, manifest)
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--validation-per-class", type=int, default=16)
    parser.add_argument("--test-per-class", type=int, default=32)
    args = parser.parse_args()
    result = acquire(args.output, args.validation_per_class, args.test_per_class)
    print(json.dumps({"complete": result["complete"], "samples": len(result["samples"]), "archives": result["archives"]}))
