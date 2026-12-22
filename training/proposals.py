"""Read-only neural annotation hints. Proposals are never review records or ground truth."""
import json
import re

import numpy as np

from beautystudio.model_store import digest

from .data import local_path


def binary_runs(mask):
    flat = np.asarray(mask, dtype=bool).ravel()
    changes = np.diff(np.pad(flat.astype(np.int8), (1, 1)))
    starts, ends = np.flatnonzero(changes == 1), np.flatnonzero(changes == -1)
    if len(starts) > 500_000:
        raise ValueError("Proposal contains too many regions; choose a different threshold.")
    return [[int(start), int(end - start), 1] for start, end in zip(starts, ends, strict=True)]


class ProposalStore:
    def __init__(self, path, workspace_path, source_rows):
        self.root, self.sha256 = path.resolve().parent, digest(path)
        manifest = json.loads(path.read_text(encoding="utf-8"))
        if (manifest.get("format_version") != 1 or manifest.get("kind") != "annotation-proposals"
                or manifest.get("ground_truth") is not False
                or manifest.get("workspace_sha256") != digest(workspace_path)):
            raise ValueError("Proposal bundle does not match this annotation workspace.")
        self.model = manifest.get("model", {})
        if (not isinstance(self.model.get("id"), str) or not 1 <= len(self.model["id"]) <= 160
                or not re.fullmatch(r"[a-f0-9]{64}", self.model.get("sha256", ""))):
            raise ValueError("Invalid proposal model identity.")
        self.rows = {}
        for row in manifest.get("samples", []):
            identifier = row["id"]
            if identifier not in source_rows or identifier in self.rows:
                raise ValueError("Unknown or duplicate proposal source.")
            original = source_rows[identifier]
            if any(row.get(key) != original[key] for key in ("width", "height", "image_sha256")):
                raise ValueError("Proposal image dimensions or checksum mismatch.")
            self.rows[identifier] = row
            self.scores(identifier)
        if not self.rows:
            raise ValueError("Proposal bundle is empty.")

    def scores(self, identifier):
        row = self.rows[identifier]
        path = local_path(self.root, row["probability"])
        if path.suffix.lower() != ".npy" or path.stat().st_size > row["width"] * row["height"] * 4 + 65536:
            raise ValueError("Invalid proposal score file format or size.")
        if digest(path) != row["probability_sha256"]:
            raise ValueError("Proposal score file changed.")
        scores = np.load(path, allow_pickle=False, mmap_mode="r")
        if not isinstance(scores, np.ndarray):
            scores.close()
            raise ValueError("Expected a single NPY proposal score array.")
        if (scores.dtype != np.float32 or scores.shape != (row["height"], row["width"])
                or not np.isfinite(scores).all() or scores.min() < 0 or scores.max() > 1):
            raise ValueError("Invalid proposal score map.")
        return scores

    def reference(self, identifier, threshold):
        if type(threshold) not in (int, float) or not np.isfinite(threshold) or not .05 <= threshold <= .95:
            raise ValueError("Proposal threshold must be between 0.05 and 0.95.")
        row = self.rows[identifier]
        return {"bundle_sha256": self.sha256, "model_id": self.model["id"],
                "model_sha256": self.model["sha256"], "probability_sha256": row["probability_sha256"],
                "threshold": float(threshold)}

    def get(self, identifier, threshold=.5):
        reference = self.reference(identifier, threshold)
        runs = binary_runs(self.scores(identifier) >= threshold)
        return {"id": identifier, "ground_truth": False, "runs": runs, "reference": reference,
                "notice": "Model hints can include moles and miss blemishes. Review every proposed region."}
