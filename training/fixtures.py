"""Synthetic engineering fixtures. Not portraits or a retouching training corpus."""
import json

import numpy as np
from PIL import Image

from .data import SPLITS


def create_fixture(directory):
    if directory.exists() and any(directory.iterdir()):
        raise ValueError("Fixture output must be new or empty.")
    directory.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)
    rows = []
    for index in range(6):
        image = np.clip(rng.normal([174, 139, 120], 4, (64, 64, 3)), 0, 255).astype(np.uint8)
        defect, protected = (np.zeros((64, 64), np.uint8) for _ in range(2))
        yy, xx = np.ogrid[:64, :64]
        defect[(xx - 18 - index) ** 2 + (yy - 24) ** 2 < 25] = 255
        protected[(xx - 44) ** 2 + (yy - 42 + index) ** 2 < 9] = 255
        image[defect > 0] = [202, 39, 51]
        image[protected > 0] = [79, 45, 28]
        for suffix, value in (("image", image), ("defect", defect), ("protected", protected)):
            Image.fromarray(value).save(directory / f"{index}-{suffix}.png")
        rows.append({"id": str(index), "image": f"{index}-image.png", "defect_mask": f"{index}-defect.png",
                     "protected_mask": f"{index}-protected.png", "subject_id": f"synthetic-{index}",
                     "session_id": f"scene-{index}", "split": SPLITS[index // 2], "annotation_kind": "synthetic"})
    manifest = {"format_version": 1,
                "dataset": {"id": "synthetic-code-test", "source": "training/fixtures.py",
                            "license": "MIT (generated fixture)", "use_scope": "commercial-allowed",
                            "rights_note": "Generated shapes, no photographs; no quality claims.",
                            "subject_groups_reviewed": True}, "samples": rows}
    path = directory / "manifest.json"
    path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return path
