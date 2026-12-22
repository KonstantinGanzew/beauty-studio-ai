"""Local, versioned pixel annotations. Human review is never inferred from a save."""
import hashlib
import json
import os
import re
import secrets
import shutil
import threading
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image

from .data import local_path, read_rgb, validate_manifest
from .proposals import ProposalStore

MAX_PIXELS = 24_000_000
MAX_RUNS = 500_000


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def decode_runs(runs, width, height):
    if not isinstance(runs, list) or len(runs) > MAX_RUNS:
        raise ValueError("Too many annotation runs.")
    if width * height > MAX_PIXELS or min(width, height) < 1:
        raise ValueError("Annotation image exceeds 24 MP.")
    labels = np.zeros(width * height, dtype=np.uint8)
    end = 0
    for run in runs:
        if (not isinstance(run, list) or len(run) != 3
                or any(type(value) is not int for value in run)):
            raise ValueError("Runs must be [integer start, integer length, integer class].")
        start, length, value = run
        if start < end or length < 1 or start + length > labels.size or value not in (1, 2):
            raise ValueError("Overlapping, unsorted or out-of-bounds annotation runs.")
        labels[start:start + length] = value
        end = start + length
    return labels.reshape(height, width)


class AnnotationStore:
    def __init__(self, path, proposals=None):
        self.root = path.resolve().parent
        self.manifest = json.loads(path.read_text(encoding="utf-8-sig"))
        if (self.manifest.get("format_version") != 1
                or self.manifest.get("kind") != "annotation-workspace"):
            raise ValueError("Expected an annotation-workspace manifest.")
        self.rows = {}
        for row in self.manifest["samples"]:
            identifier = row["id"]
            if not re.fullmatch(r"[A-Za-z0-9_-]{1,80}", identifier) or identifier in self.rows:
                raise ValueError("Invalid or duplicate sample ID.")
            if type(row.get("width")) is not int or type(row.get("height")) is not int:
                raise ValueError("Image dimensions must be integers.")
            image = read_rgb(local_path(self.root, row["image"]))
            if image.shape[:2] != (row["height"], row["width"]) or image.size // 3 > MAX_PIXELS:
                raise ValueError("Annotation image dimensions changed or exceed 24 MP.")
            if sha(local_path(self.root, row["image"])) != row["image_sha256"]:
                raise ValueError("Annotation source checksum mismatch.")
            self.rows[identifier] = row
        if not self.rows:
            raise ValueError("No annotation images.")
        self.lock = threading.Lock()
        self.annotations = self.root / "annotations"
        self.annotations.mkdir(exist_ok=True)
        if not self.annotations.resolve().is_relative_to(self.root):
            raise ValueError("Annotations directory escapes workspace.")
        self.proposals = ProposalStore(proposals, path, self.rows) if proposals else None

    def image_path(self, identifier):
        row = self.rows[identifier]
        path = local_path(self.root, row["image"])
        if sha(path) != row["image_sha256"]:
            raise ValueError("Source image changed; reload a verified workspace.")
        return path

    def get(self, identifier):
        row = self.rows[identifier]
        folder = self.annotations / identifier
        if not folder.resolve().is_relative_to(self.root):
            raise ValueError("Annotation directory escapes workspace.")
        files = sorted(folder.glob("*.json")) if folder.exists() else []
        files = [p for p in files if re.fullmatch(r"[0-9]{8}\.json", p.name)]
        if files:
            path = files[-1]
            if not path.resolve().is_relative_to(self.root):
                raise ValueError("Annotation revision escapes workspace.")
            result = json.loads(path.read_text(encoding="utf-8"))
            if result["image_sha256"] != row["image_sha256"] or result["id"] != identifier:
                raise ValueError("Annotation belongs to another source image.")
            decode_runs(result["runs"], row["width"], row["height"])
            result.setdefault("model_assistance", [])
            return result
        return {"format_version": 1, "id": identifier, "revision": 0,
                "image_sha256": row["image_sha256"], "width": row["width"], "height": row["height"],
                "status": "draft", "reviewer": "", "note": "", "complete": False,
                "confirmed_negative": False, "runs": [], "model_assistance": []}

    def summary(self):
        rows = []
        for identifier, row in self.rows.items():
            state = self.get(identifier)
            rows.append({"id": identifier, "width": row["width"], "height": row["height"],
                         "status": state["status"], "revision": state["revision"],
                         "attribution": row.get("attribution"),
                         "proposal_available": bool(self.proposals and identifier in self.proposals.rows)})
        return {"dataset": self.manifest["dataset"], "samples": rows,
                "task": self.manifest.get("task", "skin-defects")}

    def save(self, identifier, payload):
        with self.lock:
            self.image_path(identifier)
            old = self.get(identifier)
            if type(payload.get("revision")) is not int or payload["revision"] != old["revision"]:
                raise ValueError("Revision conflict: another tab saved this image. Reload first.")
            for key in ("id", "image_sha256", "width", "height"):
                if payload.get(key) != old[key]:
                    raise ValueError("Annotation source or dimensions mismatch.")
            labels = decode_runs(payload.get("runs"), old["width"], old["height"])
            status = payload.get("status")
            if status not in ("draft", "reviewed", "rejected"):
                raise ValueError("Invalid annotation status.")
            reviewer, note = payload.get("reviewer", ""), payload.get("note", "")
            if (not isinstance(reviewer, str) or len(reviewer) > 80
                    or not isinstance(note, str) or len(note) > 2000):
                raise ValueError("Invalid reviewer or note.")
            if status != "draft" and not reviewer.strip():
                raise ValueError("A reviewer alias is required to complete or exclude an image.")
            negative = payload.get("confirmed_negative") is True
            if status == "reviewed":
                if payload.get("complete") is not True:
                    raise ValueError("Explicitly confirm full-image review before completing annotation.")
                partial_skin = self.manifest.get('task') == 'partial-skin-defects'
                if partial_skin and (negative or not (labels != 0).any()):
                    raise ValueError('Partial skin review requires marked pixels and cannot confirm the whole image negative.')
                if not partial_skin and not (labels == 1).any() and not negative:
                    raise ValueError("Empty defect mask requires explicit confirmed-negative review.")
                if (labels == 1).any() and negative:
                    raise ValueError("A positive defect mask cannot be a confirmed negative.")
            assistance = list(old.get("model_assistance", []))
            requested = payload.get("model_assistance", assistance)
            if not isinstance(requested, list) or len(requested) > 64:
                raise ValueError("Invalid model assistance history.")
            for reference in requested:
                if not isinstance(reference, dict):
                    raise ValueError("Invalid proposal reference.")
                if reference in assistance:
                    continue
                if (not self.proposals or identifier not in self.proposals.rows
                        or reference != self.proposals.reference(identifier, reference.get("threshold"))):
                    raise ValueError("Proposal reference does not match the loaded bundle.")
                assistance.append(reference)
            if len(assistance) > 64:
                raise ValueError("Too many imported proposal references.")
            if len(assistance) > len(old.get("model_assistance", [])):
                self.proposals.scores(identifier)  # Recheck file integrity before recording a new import.
            result = {key: old[key] for key in ("format_version", "id", "image_sha256", "width", "height")}
            result.update(revision=old["revision"] + 1, status=status, reviewer=reviewer.strip(),
                          note=note, complete=status == "reviewed", confirmed_negative=negative,
                          runs=payload["runs"], model_assistance=assistance,
                          saved_utc=datetime.now(timezone.utc).isoformat())
            folder = self.annotations / identifier
            folder.mkdir(exist_ok=True)
            temporary = folder / (secrets.token_hex(12) + ".part")
            try:
                with temporary.open("x", encoding="utf-8") as stream:
                    json.dump(result, stream, ensure_ascii=False)
                    stream.flush()
                    os.fsync(stream.fileno())
                # Atomic, no-overwrite publication also protects against a second editor process.
                try:
                    os.link(temporary, folder / f"{result['revision']:08d}.json")
                except FileExistsError as error:
                    raise ValueError("Revision conflict: reload before saving.") from error
            finally:
                temporary.unlink(missing_ok=True)
            return result


def export_reviewed(workspace, destination):
    store = AnnotationStore(workspace)
    if store.manifest.get('task') in ('partial-vessels', 'partial-skin-defects'):
        raise ValueError('Use the task-specific partial annotation exporter; unknown pixels must not become negatives.')
    states = [(row, store.get(identifier)) for identifier, row in store.rows.items()]
    states = [(row, state) for row, state in states if state["status"] == "reviewed"]
    if len(states) < 5:
        raise ValueError("At least five fully reviewed images are needed for three splits.")
    info = store.manifest["dataset"]
    if info.get("grouping_unit") != "case" or info.get("grouping_reviewed") is not True:
        raise ValueError("This exporter requires documented source case IDs.")
    groups = {row["case_id"] for row, state in states}
    if len(groups) < 5:
        raise ValueError("At least five source cases are required.")
    split = {key: case_split(key) for key in groups}
    # Validate labels before creating an output directory. Drafts are never exported.
    positive = {name: 0 for name in ("train", "validation", "test")}
    protected = positive.copy()
    pixels_seen = {}
    for row, state in states:
        if state.get("complete") is not True or not state.get("reviewer", "").strip():
            raise ValueError("Incomplete review record.")
        labels = decode_runs(state["runs"], row["width"], row["height"])
        if not (labels == 1).any() and state.get("confirmed_negative") is not True:
            raise ValueError("Unconfirmed empty mask.")
        name = split[row["case_id"]]
        positive[name] += int((labels == 1).sum())
        protected[name] += int((labels == 2).sum())
        image = read_rgb(store.image_path(row["id"]))
        digest = hashlib.sha256(str(image.shape).encode() + image.tobytes()).hexdigest()
        if digest in pixels_seen and pixels_seen[digest] != name:
            raise ValueError("Duplicate image pixels across splits.")
        pixels_seen[digest] = name
    if any(not positive[name] or not protected[name] for name in positive):
        raise ValueError("Every fixed split needs reviewed positive defects and protected features. "
                         "Annotate more images; do not move cases between splits to pass this check.")
    destination.mkdir(parents=True, exist_ok=False)
    samples = []
    for row, state in states:
        identifier = row["id"]
        labels = decode_runs(state["runs"], row["width"], row["height"])
        shutil.copyfile(store.image_path(identifier), destination / f"{identifier}.png")
        for name, value in (("defect", 1), ("protected", 2)):
            Image.fromarray((labels == value).astype(np.uint8) * 255).save(
                destination / f"{identifier}-{name}.png")
        (destination / f"{identifier}-review.json").write_text(json.dumps(state), encoding="utf-8")
        samples.append({"id": identifier, "case_id": row["case_id"], "split": split[row["case_id"]],
                        "image": f"{identifier}.png", "defect_mask": f"{identifier}-defect.png",
                        "protected_mask": f"{identifier}-protected.png",
                        "annotation_kind": info.get("annotation_kind", "human"),
                        "model_assistance": state.get("model_assistance", []),
                        "review_revision": state["revision"]})
    # Preserve the data license and attribution instead of applying the project's MIT license.
    for name in (info.get("license_file"), "ATTRIBUTION.txt"):
        if name:
            source = local_path(store.root, name)
            shutil.copyfile(source, destination / Path(name).name)
    manifest = {"format_version": 1, "dataset": {**info, "use_scope": "research-only",
                "model_assisted_reviews": sum(bool(state.get("model_assistance")) for _, state in states),
                "model_assistance_note": "Imported hints remain disclosed after editing/undo; only explicitly reviewed masks export."},
                "samples": samples}
    path = destination / "manifest.json"
    path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    _, report = validate_manifest(path)
    (destination / "validation.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def case_split(case_id):
    """Stable even when more cases are reviewed or added to the workspace."""
    bucket = int(hashlib.sha256(("beauty-annotation-split-v1:" + case_id).encode()).hexdigest(), 16) % 100
    return "test" if bucket < 20 else "validation" if bucket < 40 else "train"
