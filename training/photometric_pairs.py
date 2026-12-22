"""Known synthetic color/light corruptions on real portraits; never professional retouch labels."""
import argparse
import hashlib
import io
import json
import shutil
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageCms

from beautystudio.model_store import ROOT, digest
from beautystudio.photometric import CHANNELS, render_rgb
from .data import local_path
from .paired_data import validate_pairs

PROTOCOL = "portrait-photometric-pairs-v1:"


def prepare_crop(rgb, labels, size=384):
    """Use published face-region labels; no identity estimation or inferred person grouping."""
    if rgb.shape[:2] != labels.shape or rgb.dtype != np.uint8 or labels.ndim != 2:
        raise ValueError("Invalid aligned RGB8 photo/labels.")
    yy, xx = np.where(labels >= 2)
    if not len(xx):
        return None
    x0, x1, y0, y1 = int(xx.min()), int(xx.max()) + 1, int(yy.min()), int(yy.max()) + 1
    if min(x1 - x0, y1 - y0) < 128:
        return None
    side = int(np.ceil(max(x1 - x0, y1 - y0) * 1.25))
    left = max(0, (x0 + x1 - side) // 2)
    top = max(0, (y0 + y1 - side) // 2)
    right, bottom = min(rgb.shape[1], left + side), min(rgb.shape[0], top + side)
    photo = rgb[top:bottom, left:right]
    # Pad the shorter dimension before resizing; never stretch facial geometry.
    pad = max(photo.shape[:2])
    canvas = np.zeros((pad, pad, 3), np.uint8)
    mask = np.zeros((pad, pad), np.uint8)
    canvas[:photo.shape[0], :photo.shape[1]] = photo
    mask[:photo.shape[0], :photo.shape[1]] = labels[top:bottom, left:right]
    canvas = cv2.resize(canvas, (size, size), interpolation=cv2.INTER_AREA if pad >= size else cv2.INTER_LINEAR)
    mask = cv2.resize(mask, (size, size), interpolation=cv2.INTER_NEAREST)
    skin = (mask == 2).astype(np.uint8)
    editable = cv2.erode(skin, np.ones((5, 5), np.uint8), borderType=cv2.BORDER_CONSTANT, borderValue=0) > 0
    if editable.sum() < size * size * .02:
        return None
    return canvas, editable, ~editable, {"bounds_xyxy": [left, top, right, bottom],
                                        "padded_side": pad, "output_size": size,
                                        "facial_skin_only": True, "skin_erosion_pixels_at_output": 2}


def corrupt(target, editable, module, seed, sign, amplitude_scale=1):
    if (module not in ("skin_tone", "dodge_burn") or sign not in (-1, 1)
            or not np.isfinite(amplitude_scale) or not 1 <= amplitude_scale <= 4):
        raise ValueError("Expected a supported module and signed corruption.")
    rng = np.random.default_rng(seed)
    height, width = editable.shape
    distance = cv2.distanceTransform(editable.astype(np.uint8), cv2.DIST_L2, 5)
    centers = np.argwhere(distance >= max(3, height * .02))
    if not len(centers):
        raise ValueError("No interior skin for a controlled corruption.")
    yy, xx = np.mgrid[:height, :width]
    fields = np.zeros((height, width, CHANNELS[module]), np.float32)
    blobs = []
    for _ in range(int(rng.integers(1, 4))):
        cy, cx = centers[int(rng.integers(len(centers)))]
        sx, sy = rng.uniform(.025, .09, 2) * [width, height]
        angle = rng.uniform(-np.pi, np.pi)
        dx, dy = xx - cx, yy - cy
        rx, ry = np.cos(angle) * dx + np.sin(angle) * dy, -np.sin(angle) * dx + np.cos(angle) * dy
        blob = np.exp(-.5 * ((rx / sx) ** 2 + (ry / sy) ** 2))
        amplitude = (rng.uniform(.12, .38, 1) if module == "dodge_burn"
                     else rng.uniform(.06, .16) * rng.choice([-1, 1], 2) * rng.uniform(.5, 1, 2)) * sign
        amplitude *= amplitude_scale
        fields += blob[..., None] * amplitude
        blobs.append({"center_xy": [int(cx), int(cy)], "sigma_xy": [float(sx), float(sy)],
                      "rotation_radians": float(angle), "peak_stops": amplitude.tolist()})
    limit = min(1., (.4 if module == "dodge_burn" else .18) * amplitude_scale)
    fields = np.clip(fields, -limit, limit)
    fields *= np.minimum(distance / max(3, height * .015), 1)[..., None]
    source = render_rgb(target, fields, module, editable, ~editable)
    if not np.array_equal(source[~editable], target[~editable]):
        raise ValueError("Synthetic corruption crossed editable support.")
    record = {"seed": seed, "sign": sign, "blobs": blobs, "limit_stops": limit,
              "field_min": float(fields.min()), "field_max": float(fields.max())}
    if amplitude_scale != 1:
        record["amplitude_scale"] = amplitude_scale
    return source, record


def build(manifest, output, module, size=384, train_scales=None):
    if module not in ("skin_tone", "dodge_burn") or size < 128 or size > 512 or size % 8:
        raise ValueError("Supported module and a multiple-of-eight crop size between 128 and 512 required.")
    if train_scales is not None:
        train_scales = list(train_scales)
        if (not train_scales or len(train_scales) > 4 or len(set(train_scales)) != len(train_scales)
                or 1 not in train_scales or not all(np.isfinite(value) and 1 <= value <= 4 for value in train_scales)):
            raise ValueError("Training scales must be unique values in [1,4], include 1, and number at most four.")
    if output.exists() and any(output.iterdir()):
        raise ValueError("Use a new empty pair dataset directory.")
    acquired = json.loads(manifest.read_text(encoding="utf-8-sig"))
    if acquired.get("complete") is not True or acquired.get("protocol", {}).get("name") != "beauty-photometric-portraits-v1:":
        raise ValueError("Expected a complete photometric portrait acquisition.")
    output.mkdir(parents=True, exist_ok=True)
    info = {**acquired["dataset"], "id": f"portrait-{module}-synthetic-v1", "use_scope": "research-only",
            "use_scope_note": "This experiment is restricted to local research; the source license is not an NC license.",
            "changes": "ICC to sRGB if tagged; face crop, padding, resize, skin erosion and synthetic photometric corruption.",
            "adaptation_license": "Same EasyPortrait public license with attribution and conditions reserved; see included PDFs.",
            "subject_groups_reviewed": True, "alignment_reviewed": True, "effect_isolation_reviewed": True,
            "grouping_basis": "Published subject IDs, one image per ID; session IDs conservatively grouped by that ID.",
            "review_basis": "Programmatic checks of source metadata, exact shared pixels and known synthetic operators; no human retouch review.",
            "professional_targets": False, "face_and_body_coverage": "face only"}
    info["license_files"] = [{"path": f"EasyPortrait-{language}.pdf",
                              "sha256": digest(ROOT / f"licenses/EasyPortrait-{language}.pdf")}
                             for language in ("en", "ru")]
    result = {"format_version": 1, "task": module, "dataset": info, "samples": [], "skipped": [],
              "source_manifest_sha256": digest(manifest), "protocol": PROTOCOL,
              "test_policy": "No test images or targets used for optimizer steps or epoch selection."}
    if train_scales is not None:
        result["training_curriculum"] = {"protocol": "train-only-amplitude-mixture-v2", "scales": train_scales,
                                         "validation_and_test_protocol_unchanged": True,
                                         "note": "Stronger synthetic training disturbances are not professional retouch labels."}
        info["changes"] += " Training only: paired positive/negative amplitude mixture " + str(train_scales) + "."
    for language in ("en", "ru"):
        shutil.copyfile(ROOT / f"licenses/EasyPortrait-{language}.pdf", output / f"EasyPortrait-{language}.pdf")
    (output / "ATTRIBUTION.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    for row in acquired["samples"]:
        image_path = local_path(manifest.parent, row["image"])
        labels_path = local_path(manifest.parent, row["annotation"])
        if digest(image_path) != row["image_sha256"] or digest(labels_path) != row["annotation_sha256"]:
            raise ValueError("Acquired image or mask changed.")
        with Image.open(image_path) as image:
            tagged = bool(image.info.get("icc_profile"))
            if tagged:
                image = ImageCms.profileToProfile(image, ImageCms.ImageCmsProfile(io.BytesIO(image.info["icc_profile"])),
                                                  ImageCms.createProfile("sRGB"), outputMode="RGB")
            rgb = np.array(image)
        with Image.open(labels_path) as image:
            labels = np.array(image)
        crop = prepare_crop(rgb, labels, size)
        if crop is None:
            result["skipped"].append({"id": row["id"], "reason": "face too small or insufficient facial skin"})
            continue
        target, editable, protected, geometry = crop
        directory = output / row["id"]
        directory.mkdir()
        for name, array in (("target", target), ("editable", editable.astype(np.uint8) * 255),
                            ("protected", protected.astype(np.uint8) * 255)):
            Image.fromarray(array).save(directory / f"{name}.png")
        variants = ([(1, 0)] + [(scale, sign) for scale in train_scales for sign in (-1, 1)]
                    if train_scales is not None and row["split"] == "train" else [(1, 0), (1, -1), (1, 1), (1, 1)])
        for variant, (scale, sign) in enumerate(variants):
            seed = int(hashlib.sha256((PROTOCOL + row["id"] + module + str(variant)).encode()).hexdigest()[:8], 16)
            source, corruption = ((target, None) if variant == 0 else corrupt(target, editable, module, seed, sign, scale))
            if corruption is not None and np.array_equal(source, target):
                raise ValueError("Degenerate synthetic corruption.")
            Image.fromarray(source).save(directory / f"source-{variant}.png")
            prefix = row["id"] + "/"
            result["samples"].append({"id": row["id"] + f"-{variant}", "image": prefix + f"source-{variant}.png",
                                      "target": prefix + "target.png", "editable_mask": prefix + "editable.png",
                                      "protected_mask": prefix + "protected.png", "subject_id": row["subject_id"],
                                      "session_id": "published-subject:" + row["subject_id"],
                                      "split": "validation" if row["split"] == "val" else row["split"],
                                      "annotation_kind": "synthetic", "pair_kind": "identity" if variant == 0 else "correction",
                                      "source_photo_sha256": row["image_sha256"], "geometry": geometry,
                                      "color_conversion": "embedded ICC to sRGB" if tagged else "assumed sRGB (untagged)",
                                      "corruption": corruption})
    path = output / "manifest.json"
    path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    _, audit = validate_pairs(path)
    (output / "audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(json.dumps({"samples": audit["samples"], "skipped": len(result["skipped"]), "fingerprint": audit["fingerprint"]}))
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--module", choices=["skin_tone", "dodge_burn"], required=True)
    parser.add_argument("--size", type=int, default=384)
    parser.add_argument("--train-scales", type=float, nargs="+", help="Optional stronger training-only amplitude mixture, e.g. 1 2 4. Validation/test stay unchanged.")
    args = parser.parse_args()
    build(args.manifest, args.output, args.module, args.size, args.train_scales)
