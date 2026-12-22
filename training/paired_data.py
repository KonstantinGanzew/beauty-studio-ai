"""Aligned per-effect references, separately audited from blemish segmentation labels."""
import hashlib
import json
from collections import Counter, OrderedDict

import numpy as np

from beautystudio.photometric import CHANNELS

from .data import SPLITS, local_path, read_mask, read_rgb


class PairCache:
    """Byte-bounded decoded-pair cache for a dataset already validated before training."""
    def __init__(self, root, budget_mib=256):
        if not isinstance(budget_mib, int) or not 0 <= budget_mib <= 4096:
            raise ValueError("Pair cache budget must be an integer between 0 and 4096 MiB.")
        self.root, self.budget = root, budget_mib * 1024 * 1024
        self.items, self.bytes = OrderedDict(), 0

    def read(self, row):
        key = row["id"]
        if key in self.items:
            self.items.move_to_end(key)
            return self.items[key]
        arrays = read_pair(self.root, row)
        size = sum(array.nbytes for array in arrays)
        if size <= self.budget:
            while self.bytes + size > self.budget:
                _, removed = self.items.popitem(last=False)
                self.bytes -= sum(array.nbytes for array in removed)
            for array in arrays:
                array.flags.writeable = False
            self.items[key] = arrays
            self.bytes += size
        return arrays


def read_pair(root, row):
    source = read_rgb(local_path(root, row["image"]))
    target = read_rgb(local_path(root, row["target"]))
    if source.shape != target.shape:
        raise ValueError(f"Source/target dimensions differ: {row['id']}")
    editable = read_mask(local_path(root, row["editable_mask"]), source.shape[:2])
    protected = read_mask(local_path(root, row["protected_mask"]), source.shape[:2])
    if (editable & protected).any():
        raise ValueError(f"Editable and protected masks overlap: {row['id']}")
    if not editable.any():
        raise ValueError(f"Pair has no editable pixels: {row['id']}")
    if row["pair_kind"] == "identity" and not np.array_equal(source, target):
        raise ValueError(f"Identity reference differs from source: {row['id']}")
    return source, target, editable, protected


def validate_pairs(path):
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    if data.get("format_version") != 1 or data.get("task") not in CHANNELS:
        raise ValueError("Expected paired format_version=1 and task skin_tone, dodge_burn or mattifier.")
    info = data.get("dataset", {})
    for key in ("id", "source", "license", "rights_note"):
        if not isinstance(info.get(key), str) or not info[key].strip():
            raise ValueError(f"Missing dataset provenance: {key}")
    if info.get("use_scope") not in ("research-only", "commercial-allowed", "unknown"):
        raise ValueError("Declare dataset use_scope.")
    for key in ("subject_groups_reviewed", "alignment_reviewed", "effect_isolation_reviewed"):
        if info.get(key) is not True:
            raise ValueError(f"Paired dataset needs {key}; dimensions alone do not prove alignment/effect isolation.")
    if not isinstance(data.get("samples"), list) or not data["samples"]:
        raise ValueError("Paired dataset is empty.")
    counts, kinds, identities, corrected, protected_counts = (Counter() for _ in range(5))
    ids, groups, decoded = set(), {}, {}
    fingerprint = hashlib.sha256(json.dumps(data, sort_keys=True, ensure_ascii=False).encode())
    root = path.resolve().parent
    for row in data["samples"]:
        for key in ("id", "image", "target", "editable_mask", "protected_mask", "subject_id", "session_id"):
            if not isinstance(row.get(key), str) or not row[key].strip():
                raise ValueError(f"Paired sample must declare {key}.")
        split = row.get("split")
        if split not in SPLITS or row["id"] in ids:
            raise ValueError("Invalid split or duplicate sample ID.")
        if row.get("annotation_kind") not in ("human", "synthetic"):
            raise ValueError("References must be reviewed human work or explicitly synthetic fixtures.")
        if row.get("pair_kind") not in ("correction", "identity"):
            raise ValueError("Declare pair_kind as correction or identity.")
        ids.add(row["id"])
        for key in ("subject_id", "session_id"):
            group = (key, row[key])
            if group in groups and groups[group] != split:
                raise ValueError(f"Split leakage through {key}: {row[key]}")
            groups[group] = split
        source, target, editable, protected = read_pair(root, row)
        if data["task"] == "mattifier" and np.any(
                target[editable].astype(np.int16) > source[editable].astype(np.int16) + 1):
            raise ValueError(f"Mattifier reference brightens pixels; isolate specular subtraction: {row['id']}")
        for array in (source, target):
            # A reference reused as another split's source also leaks appearance.
            digest = hashlib.sha256(str(array.shape).encode() + array.tobytes()).hexdigest()
            if digest in decoded and decoded[digest] != split:
                raise ValueError(f"Source/reference pixels reused across splits: {row['id']}")
            decoded[digest] = split
        for array in (source, target, editable, protected):
            fingerprint.update(str(array.shape).encode())
            fingerprint.update(array.tobytes())
        counts[split] += 1
        kinds[row["annotation_kind"]] += 1
        identities[split] += row["pair_kind"] == "identity"
        corrected[split] += row["pair_kind"] == "correction"
        protected_counts[split] += int(protected.sum())
    if any(not identities[split] or not corrected[split] or not protected_counts[split] for split in SPLITS):
        raise ValueError("Each split needs correction pairs, identity controls and protected examples.")
    audit = {"task": data["task"], "dataset": info, "samples": dict(counts), "annotation_kinds": dict(kinds),
             "identity_controls": dict(identities), "correction_pairs": dict(corrected),
             "protected_pixels": dict(protected_counts), "fingerprint": fingerprint.hexdigest(),
             "status": "paired-data-validation-only",
             "limitations": ["Human review must verify correspondence, isolation of the effect and subject groups.",
                             "A complete Beauty retouch is not an isolated photometric target."]}
    return data, audit
