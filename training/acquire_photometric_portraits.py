"""Acquire separate official train/val/test subjects for synthetic photometric pretraining."""
import argparse
import csv
import hashlib
import io
import json
import re
import shutil
import zlib
from collections import defaultdict
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
from PIL import Image

from beautystudio.model_store import ROOT, digest
from .acquire_easyportrait import BASE, META_SHA256, REVISION, write_manifest
from .data import local_path
from .remote_zip import RemoteZipReader

PROTOCOL = "beauty-photometric-portraits-v1:"


def select_subjects(rows, excluded, quotas):
    groups = defaultdict(set)
    for row in rows:
        if (not re.fullmatch(r"[a-f0-9-]{36}", row["image_name"])
                or not row["user_id"] or row["set"] not in ("train", "val", "test")):
            raise ValueError("Invalid official metadata row.")
        groups[row["user_id"]].add(row["set"])
    if any(len(splits) != 1 for splits in groups.values()):
        raise ValueError("Official subject IDs overlap splits.")
    selected, used = [], set(excluded)
    for split, quota in quotas.items():
        candidates = sorted((row for row in rows if row["set"] == split),
                            key=lambda row: hashlib.sha256((PROTOCOL + row["image_name"]).encode()).hexdigest())
        count = 0
        for row in candidates:
            if row["user_id"] in used:
                continue
            selected.append(row)
            used.add(row["user_id"])
            count += 1
            if count == quota:
                break
        if count != quota:
            raise ValueError(f"Not enough unused subjects in {split}.")
    return selected, len(groups)


def member(archive, name, path):
    info = archive.getinfo(name)
    if info.file_size > 32 * 1024 * 1024:
        raise ValueError("Unexpectedly large photo or annotation.")
    data = path.read_bytes() if path.exists() else archive.read(info)
    if len(data) != info.file_size or zlib.crc32(data) != info.CRC:
        raise ValueError("Cached member differs from the official archive.")
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + ".part")
        temporary.write_bytes(data)
        temporary.replace(path)
    return data


def verify_excluded_pixels(selected, excludes):
    new_pixels = {row["pixel_sha256"] for row in selected["samples"]}
    checked = 0
    for path in excludes:
        excluded = json.loads(path.read_text(encoding="utf-8-sig"))
        for row in excluded["samples"]:
            photo = local_path(path.parent, row["image"])
            if digest(photo) != row["image_sha256"]:
                raise ValueError("An excluded evaluation photo changed.")
            with Image.open(photo) as image:
                if image.width * image.height > 60_000_000 or image.mode != "RGB":
                    raise ValueError("Invalid excluded RGB photo.")
                rgb = np.asarray(image)
                checksum = hashlib.sha256(str(rgb.shape).encode() + rgb.tobytes()).hexdigest()
            if checksum in new_pixels:
                raise ValueError("A selected photo duplicates pixels from prior evaluation.")
            checked += 1
    return {"prior_evaluation_images_checked": checked, "exact_pixel_duplicates": 0,
            "scope": "Exact decoded pixels only; no biometric or near-duplicate identity comparison."}


def acquire(output, metadata, excludes, train_count=128, validation_count=16, test_count=16):
    quotas = {"train": train_count, "val": validation_count, "test": test_count}
    if any(not 1 <= count <= 512 for count in quotas.values()):
        raise ValueError("Each split quota must be between 1 and 512.")
    excluded, exclude_hashes = set(), []
    for path in excludes:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        if data.get("complete") is not True:
            raise ValueError("Exclusion manifests must be complete.")
        excluded.update(row["subject_id"] for row in data["samples"])
        exclude_hashes.append(digest(path))
    if metadata is None:
        output.mkdir(parents=True, exist_ok=True)
        metadata = output / "meta.zip"
        if not metadata.exists():
            with urlopen(BASE + "meta.zip", timeout=60) as response:
                data = response.read(8 * 1024 * 1024)
            if hashlib.sha256(data).hexdigest() != META_SHA256:
                raise ValueError("Official metadata changed.")
            metadata.write_bytes(data)
    if digest(metadata) != META_SHA256:
        raise ValueError("Unexpected official metadata checksum.")
    with ZipFile(metadata) as archive:
        rows = list(csv.DictReader(io.StringIO(archive.read("meta.tsv").decode("utf-8-sig"))))
    selected, groups = select_subjects(rows, excluded, quotas)
    protocol = {"name": PROTOCOL, "quotas": quotas, "exclude_manifest_sha256": sorted(exclude_hashes),
                "excluded_subjects": len(excluded), "groups_checked_across_metadata": groups,
                "order": "SHA256(protocol + UUID); one frame per published subject ID",
                "selection_by_model_output_or_retouched_target": False}
    attribution = {"id": "easyportrait-photometric-v1", "source": "https://github.com/hukenovs/easyportrait",
                   "revision": REVISION, "authors": "Alexander Kapitanov, Karina Kvanchiani and contributors",
                   "license": "EasyPortrait public license with attribution and conditions reserved (custom)",
                   "changes": "Subset selection only; original photo and annotation bytes retained.",
                   "purpose": "Local synthetic photometric pretraining and separate validation/test controls.",
                   "rights_note": "Custom license is not CC BY-SA. Retain attribution, terms and change notices; "
                                 "personal rights and trademarks are not granted. No claim of cleared commercial deployment."}
    output.mkdir(parents=True, exist_ok=True)
    checkpoint = output / "manifest.json"
    if checkpoint.exists() and json.loads(checkpoint.read_text())["protocol"] != protocol:
        raise ValueError("Use a new folder for a different protocol.")
    for language in ("en", "ru"):
        shutil.copyfile(ROOT / f"licenses/EasyPortrait-{language}.pdf", output / f"EasyPortrait-{language}.pdf")
    if metadata.resolve() != (output / "meta.zip").resolve():
        shutil.copyfile(metadata, output / "meta.zip")
    write_manifest(output / "ATTRIBUTION.json", attribution)
    result = {"format_version": 1, "dataset": attribution, "protocol": protocol,
              "metadata_sha256": META_SHA256, "samples": [], "archives": {}, "complete": False}
    pixels_seen = {}
    with RemoteZipReader(BASE + "annotations.zip") as mask_remote, ZipFile(mask_remote) as masks:
        for split in quotas:
            with RemoteZipReader(BASE + f"{split}.zip") as remote, ZipFile(remote) as photos:
                for row in (row for row in selected if row["set"] == split):
                    identifier = row["image_name"]
                    image_name, mask_name = f"images/{split}/{identifier}.jpg", f"annotations/{split}/{identifier}.png"
                    raw = member(photos, image_name, output / image_name)
                    raw_mask = member(masks, mask_name, output / mask_name)
                    with Image.open(io.BytesIO(raw)) as image, Image.open(io.BytesIO(raw_mask)) as mask:
                        if image.mode != "RGB" or image.getexif().get(274, 1) != 1 or image.size != mask.size:
                            raise ValueError("Image/mask orientation, mode or dimensions differ.")
                        label, rgb = np.asarray(mask), np.asarray(image)
                        if label.ndim != 2 or label.dtype != np.uint8 or label.max() > 8:
                            raise ValueError("Invalid label map.")
                        pixel_hash = hashlib.sha256(str(rgb.shape).encode() + rgb.tobytes()).hexdigest()
                        if pixel_hash in pixels_seen and pixels_seen[pixel_hash] != split:
                            raise ValueError("Exact decoded photo duplicated across splits.")
                        pixels_seen[pixel_hash] = split
                        record = {"id": identifier, "subject_id": row["user_id"], "split": split,
                                  "image": image_name, "annotation": mask_name, "width": image.width,
                                  "height": image.height, "image_sha256": hashlib.sha256(raw).hexdigest(),
                                  "annotation_sha256": hashlib.sha256(raw_mask).hexdigest(), "pixel_sha256": pixel_hash}
                    result["samples"].append(record)
                    write_manifest(checkpoint, result)
                    if len(result["samples"]) % 8 == 0:
                        print(json.dumps({"selected": len(result["samples"]), "total": len(selected)}), flush=True)
                result["archives"][f"{split}.zip"] = {"etag": remote.etag, "bytes": remote.size,
                                                       "transferred_bytes": remote.transferred_bytes}
        result["archives"]["annotations.zip"] = {"etag": mask_remote.etag, "bytes": mask_remote.size,
                                                  "transferred_bytes": mask_remote.transferred_bytes}
    result["prior_evaluation_pixel_audit"] = verify_excluded_pixels(result, excludes)
    result["complete"] = True
    write_manifest(checkpoint, result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--metadata", type=Path)
    parser.add_argument("--exclude", type=Path, action="append", default=[])
    parser.add_argument("--train-count", type=int, default=128)
    parser.add_argument("--validation-count", type=int, default=16)
    parser.add_argument("--test-count", type=int, default=16)
    args = parser.parse_args()
    acquire(args.output, args.metadata, args.exclude, args.train_count, args.validation_count, args.test_count)
