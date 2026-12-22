"""Acquire a small, reproducible SCIN annotation queue; never invent pixel labels."""
import argparse
import ast
import csv
import hashlib
import io
import json
import re
from pathlib import Path
from urllib.request import urlopen

import numpy as np
from PIL import Image, ImageCms, ImageOps

BASE = "https://storage.googleapis.com/dx-scin-public-data/"
COMMIT = "b5a498233ef23b24c2f9fdb41b53e162c6eeb98d"
METADATA = {
    "scin_cases.csv": "7923ee9ba9775af413ca115c4587dc1bd32259d7936aa97fa80d88dd616ca3c3",
    "scin_labels.csv": "616ad03c24c304f5f7ef01b4116e4d3274f1c71c9b19a0e3d5620698b081a9fe",
}
PROTOCOL = "beauty-scin-annotation-v1:"
MAX_BYTES = 32 * 1024**2


def sha(data):
    return hashlib.sha256(data).hexdigest()


def write_identical_or_new(path, data):
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError(f"Existing prepared file differs; preserve it and use a new output: {path.name}")
    else:
        with path.open("xb") as stream:
            stream.write(data)


def download(url, destination, expected=None):
    if destination.exists():
        data = destination.read_bytes()
    else:
        with urlopen(url, timeout=60) as response:
            data = response.read(MAX_BYTES + 1)
        if len(data) > MAX_BYTES:
            raise ValueError("Download exceeds 32 MiB.")
        if expected and sha(data) != expected:
            raise ValueError("Upstream metadata changed; review the new release before using it.")
        temporary = destination.with_suffix(destination.suffix + ".part")
        temporary.write_bytes(data)
        temporary.replace(destination)
    if len(data) > MAX_BYTES or (expected and sha(data) != expected):
        raise ValueError("Cached file size/checksum mismatch.")
    return data


def select_cases(cases, labels):
    """One close-up per case. Case labels are selection metadata, NOT mask targets."""
    selected = []
    if len({row["case_id"] for row in cases}) != len(cases):
        raise ValueError("Duplicate case IDs.")
    if len({row["case_id"] for row in labels}) != len(labels):
        raise ValueError("Duplicate label case IDs.")
    by_case = {row["case_id"]: row for row in labels}
    for case in cases:
        row = by_case.get(case["case_id"])
        if row is None:
            raise ValueError("Case has no label metadata row.")
        weights = ast.literal_eval(row["weighted_skin_condition_label"] or "{}")
        if not isinstance(weights, dict) or any(
                not isinstance(k, str) or type(v) not in (int, float) or not 0 <= v <= 1
                for k, v in weights.items()):
            raise ValueError("Invalid case-level label weights.")
        if (case["body_parts_head_or_neck"] != "YES" or not weights
                or weights.get("Acne", 0) < 0.5 or weights["Acne"] != max(weights.values())):
            continue
        choices = [case[f"image_{i}_path"] for i in range(1, 4)
                   if case[f"image_{i}_shot_type"] == "CLOSE_UP" and case[f"image_{i}_path"]]
        if not choices:
            continue
        source = choices[0]
        # Source metadata is untrusted: permit only the published bucket's image keys.
        if not re.fullmatch(r"(?:dataset/)?images/[A-Za-z0-9_-]+\.(?:jpg|jpeg|png)", source):
            raise ValueError("Unexpected SCIN image key.")
        if not source.startswith("dataset/"):
            source = "dataset/" + source
        selected.append({"case_id": case["case_id"], "source_key": source,
                         "selection_weight": weights["Acne"], "release": case["release"]})
    return sorted(selected, key=lambda row: sha((PROTOCOL + row["case_id"]).encode()))


def normalized_rgb(data):
    with Image.open(io.BytesIO(data)) as original:
        if original.width * original.height > 24_000_000:
            raise ValueError("Annotation editor supports up to 24 MP.")
        image = ImageOps.exif_transpose(original).convert("RGB")
        profile = original.info.get("icc_profile")
        if profile:
            image = ImageCms.profileToProfile(image, ImageCms.ImageCmsProfile(io.BytesIO(profile)),
                                             ImageCms.createProfile("sRGB"), outputMode="RGB")
        image.info.clear()
        return image.copy(), bool(profile)


def acquire(output):
    output.mkdir(parents=True, exist_ok=True)
    tables = {}
    for name, checksum in METADATA.items():
        data = download(BASE + "dataset/" + name, output / name, checksum)
        tables[name] = list(csv.DictReader(io.StringIO(data.decode("utf-8-sig"))))
    license_path = Path(__file__).resolve().parents[1] / "licenses" / "SCIN.txt"
    license_data = license_path.read_bytes()
    write_identical_or_new(output / "SCIN.txt", license_data)
    chosen = select_cases(tables["scin_cases.csv"], tables["scin_labels.csv"])
    if not chosen:
        raise ValueError("No cases meet the fixed selection protocol.")
    original_dir, image_dir = output / "originals", output / "images"
    original_dir.mkdir(exist_ok=True)
    image_dir.mkdir(exist_ok=True)
    rows, seen, duplicates = [], set(), 0
    previous_path = output / "acquisition.json"
    previous = json.loads(previous_path.read_text(encoding="utf-8")) if previous_path.exists() else {}
    prior = {row["id"]: row for row in previous.get("samples", [])}
    for index, row in enumerate(chosen):
        identifier = f"scin-{index:04d}"
        suffix = Path(row["source_key"]).suffix
        original_path = original_dir / (identifier + suffix)
        data = download(BASE + row["source_key"], original_path,
                        prior.get(identifier, {}).get("original_sha256"))
        image, converted = normalized_rgb(data)
        pixels = np.array(image)
        decoded_hash = sha(str(pixels.shape).encode() + pixels.tobytes())
        if decoded_hash in seen:
            duplicates += 1
            continue
        seen.add(decoded_hash)
        dest = image_dir / (identifier + ".png")
        encoded = io.BytesIO()
        image.save(encoded, format="PNG")
        write_identical_or_new(dest, encoded.getvalue())
        rows.append({**row, "id": identifier, "image": dest.relative_to(output).as_posix(),
                     "image_sha256": sha(dest.read_bytes()), "width": image.width,
                     "height": image.height, "original_sha256": sha(data),
                     "original": original_path.relative_to(output).as_posix(),
                     "decoded_sha256": decoded_hash, "icc_converted_to_srgb": converted})
        print(f"Prepared {len(rows)}/{len(chosen)}", flush=True)
    info = {"id": "scin-acne-annotation-v1", "source": "https://github.com/google-research-datasets/scin",
            "license": "SCIN Data Use License", "license_file": "SCIN.txt",
            "rights_note": "Google SCIN; attribution and prohibition of re-identification/re-linking. "
                          "Originals retained; annotation PNGs upright RGB8, ICC converted if present, "
                          "otherwise assumed sRGB. No source pixel masks exist.",
            "use_scope": "research-only", "grouping_unit": "case",
            "grouping_reviewed": True, "subject_groups_reviewed": False,
            "grouping_note": "One image per source case. Cases are NOT known unique persons; "
                             "no identity matching or re-linking is attempted."}
    manifest = {"format_version": 1, "kind": "annotation-workspace", "dataset": info,
                "samples": rows, "split_policy": "Unassigned until reviewed mask export."}
    workspace_path = output / "workspace.json"
    if workspace_path.exists():
        if json.loads(workspace_path.read_text(encoding="utf-8")) != manifest:
            raise ValueError("Existing workspace differs; preserve it and use a new output directory.")
    else:
        write_identical_or_new(workspace_path, json.dumps(manifest, indent=2).encode("utf-8"))
    report = {"protocol": PROTOCOL, "source_commit": COMMIT, "metadata_sha256": METADATA,
              "license_sha256": sha(license_data), "selected_cases": len(chosen),
              "downloaded_images": len(chosen), "prepared_images": len(rows),
              "exact_duplicate_images_skipped": duplicates,
              "pixel_annotations": 0, "training_performed": False, "samples": rows,
              "limitations": ["Case-level labels do not localize defects or verify cosmetic repair targets.",
                              "Head/neck is case-level self-report; each image needs visual screening.",
                              "No verified subject-disjoint split; no re-identification permitted.",
                              "Small convenience subset, not a representative Beauty training corpus."]}
    previous_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    (output / "ATTRIBUTION.txt").write_text(
        "SCIN: Google Research and volunteer contributors. Ward et al., JAMA Network Open (2024).\n"
        "https://doi.org/10.1001/jamanetworkopen.2024.46615\n"
        "https://github.com/google-research-datasets/scin\n"
        "SCIN Data Use License applies to the images and metadata; see SCIN.txt, including warranties.\n"
        "Modified: selected one close-up per case; upright RGB8 PNG copies; no pixel labels supplied.\n",
        encoding="utf-8")
    return {key: value for key, value in report.items() if key != "samples"}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("data/local/scin-acne-annotation-v1"))
    args = parser.parse_args()
    print(json.dumps(acquire(args.output), indent=2))
