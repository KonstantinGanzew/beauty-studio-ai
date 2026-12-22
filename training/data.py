"""Versioned local datasets, binary annotations and leakage checks."""
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image, ImageCms

SPLITS = ("train", "validation", "test")


def local_path(root: Path, value: str) -> Path:
    if not isinstance(value, str) or not value or Path(value).is_absolute():
        raise ValueError("Dataset paths must be relative to the manifest.")
    path = (root / value).resolve()
    if not path.is_relative_to(root.resolve()) or not path.is_file():
        raise ValueError(f"Missing file or path outside dataset: {value}")
    return path


def read_rgb(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        if image.mode != "RGB" or image.getexif().get(274, 1) != 1:
            raise ValueError(f"Convert to upright RGB8 sRGB first: {path.name}")
        from beautystudio.imaging import png_bit_depth

        if (image.format == "PNG" and png_bit_depth(path) != 8) or (
                image.format == "TIFF" and max(image.tag_v2.get(258, (8,))) > 8):
            raise ValueError(f"Training currently requires RGB8, not RGB16: {path.name}")
        if image.width * image.height > 60_000_000:
            raise ValueError("Maximum training image size is 60 MP.")
        if image.info.get("icc_profile"):
            import io
            profile = ImageCms.ImageCmsProfile(io.BytesIO(image.info["icc_profile"]))
            if "srgb" not in ImageCms.getProfileDescription(profile).lower():
                raise ValueError(f"Convert profile to sRGB first: {path.name}")
        return np.array(image)


def read_mask(path: Path, shape: tuple[int, int]) -> np.ndarray:
    with Image.open(path) as image:
        if image.mode not in ("1", "L") or image.size != (shape[1], shape[0]):
            raise ValueError(f"Mask must be binary, single-channel and aligned: {path.name}")
        mask = np.array(image.convert("L"))
    if not np.isin(mask, [0, 255]).all():
        raise ValueError(f"Only 0 and 255 are allowed in annotation masks: {path.name}")
    return mask > 0


def read_sample(root: Path, sample: dict):
    image = read_rgb(local_path(root, sample["image"]))
    defect = read_mask(local_path(root, sample["defect_mask"]), image.shape[:2])
    protected = read_mask(local_path(root, sample["protected_mask"]), image.shape[:2])
    if (defect & protected).any():
        raise ValueError(f"Defect and protected annotations overlap: {sample['id']}")
    return image, defect, protected


def validate_manifest(path: Path) -> tuple[dict, dict]:
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    if data.get("format_version") != 1:
        raise ValueError("Expected dataset format_version=1.")
    info = data.get("dataset", {})
    for key in ("id", "source", "license", "rights_note"):
        if not isinstance(info.get(key), str) or not info[key].strip():
            raise ValueError(f"Dataset provenance is missing {key}.")
    if info.get("use_scope") not in ("research-only", "commercial-allowed", "unknown"):
        raise ValueError("Declare dataset use_scope; the declaration is not a license grant.")
    grouping = info.get("grouping_unit", "subject")
    if grouping == "case":
        if (info.get("grouping_reviewed") is not True or info.get("use_scope") != "research-only"
                or not info.get("grouping_note", "").strip()):
            raise ValueError("Case-only groups require documented review and research-only scope.")
        group_keys = ("case_id",)
    elif grouping == "subject":
        if info.get("subject_groups_reviewed") is not True:
            raise ValueError("Review subject/session groups before training; random file splits leak.")
        group_keys = ("subject_id", "session_id")
    else:
        raise ValueError("Unknown grouping unit.")
    rows = data.get("samples")
    if not isinstance(rows, list) or not rows:
        raise ValueError("Dataset has no samples.")
    seen_ids, grouped, pixels_seen = set(), {}, {}
    counts, positive, protected_counts, kinds = Counter(), Counter(), Counter(), Counter()
    fingerprint = hashlib.sha256()
    fingerprint.update(json.dumps(data, sort_keys=True, ensure_ascii=False).encode())
    root = path.resolve().parent
    for row in rows:
        for key in ("id", "image", "defect_mask", "protected_mask", *group_keys):
            if not isinstance(row.get(key), str) or not row[key].strip():
                raise ValueError(f"Sample must declare {key}.")
        split = row.get("split")
        if split not in SPLITS or row["id"] in seen_ids:
            raise ValueError("Invalid split or duplicate sample ID.")
        if row.get("annotation_kind") not in ("human", "synthetic"):
            raise ValueError("Defect masks must be reviewed human labels or declared synthetic fixtures.")
        seen_ids.add(row["id"])
        for key in group_keys:
            group = (key, row[key])
            if group in grouped and grouped[group] != split:
                raise ValueError(f"Split leakage through {key}: {row[key]}")
            grouped[group] = split
        image, defect, protected = read_sample(root, row)
        # Decoded pixels catch exact duplicates even if PNG/JPEG metadata differs.
        pixel_hash = hashlib.sha256(str(image.shape).encode() + image.tobytes()).hexdigest()
        if pixel_hash in pixels_seen and pixels_seen[pixel_hash] != split:
            raise ValueError(f"Duplicate image pixels across splits: {row['id']}")
        pixels_seen[pixel_hash] = split
        for array in (image, defect, protected):
            fingerprint.update(str(array.shape).encode())
            fingerprint.update(array.tobytes())
        if row.get("target"):
            target = read_rgb(local_path(root, row["target"]))
            if target.shape != image.shape:
                raise ValueError(f"Unaligned target dimensions: {row['id']}")
            fingerprint.update(target.tobytes())
        counts[split] += 1
        positive[split] += int(defect.sum())
        protected_counts[split] += int(protected.sum())
        kinds[row["annotation_kind"]] += 1
    if any(not counts[split] or not positive[split] for split in SPLITS):
        raise ValueError("Train, validation and test each need images and positive defect pixels.")
    if any(not protected_counts[split] for split in SPLITS):
        raise ValueError("Each split needs reviewed protected examples (moles/freckles/etc.).")
    report = {"dataset": info, "samples": dict(counts), "defect_pixels": dict(positive),
              "protected_pixels": dict(protected_counts), "annotation_kinds": dict(kinds),
              "fingerprint": fingerprint.hexdigest(), "status": "data-validation-only",
              "limitations": ["Near-duplicates and incorrect subject IDs need human review.",
                              "Binary masks and image dimensions do not prove annotation quality."]}
    if grouping == "case":
        report["limitations"].append(
            "Case-separated only: different case IDs do NOT establish different people. "
            "No subject-disjoint performance or production-readiness claim is permitted.")
    return data, report
