"""Procedural diffuse/specular pairs; engineering fixtures, never human skin evidence."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from beautystudio.photometric import SATURATION_LINEAR, linear_to_srgb


def scene(seed, size=128, correction=True):
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[-1:1:complex(size), -1:1:complex(size)].astype(np.float32)
    # Curved dielectric patch, independent diffuse and specular illumination.
    nx, ny = x * rng.uniform(.25, .6), y * rng.uniform(.25, .6)
    normals = np.stack((nx, ny, np.sqrt(np.maximum(1 - nx * nx - ny * ny, .01))), axis=-1)
    light = np.array([*rng.uniform(-.6, .6, 2), 1.0], dtype=np.float32)
    light /= np.linalg.norm(light)
    shading = .25 + .65 * np.maximum(normals @ light, 0)
    albedo = np.array([1.0, rng.uniform(.38, .8), rng.uniform(.25, .7)], dtype=np.float32) * rng.uniform(.10, .48)
    texture = rng.normal(0, .012, (size, size)).astype(np.float32)
    texture += .018 * np.sin(x * 95 + y * 31) * np.sin(y * 88 - x * 17)
    diffuse = albedo * shading[..., None] * (1 + texture[..., None])
    # Dark marks and intentional light pigment patches are not specular defects.
    for _ in range(8):
        cx, cy = rng.uniform(-.9, .9, 2)
        mark = (x - cx) ** 2 + (y - cy) ** 2 < rng.uniform(.015, .06) ** 2
        diffuse[mark] *= rng.uniform(.3, .7)
    if seed % 4 == 0:
        patch = (x - .45) ** 2 + (y + .4) ** 2 < .22 ** 2
        diffuse[patch] = rng.uniform(.55, .9) * (1 + texture[patch, None])
    specular = np.zeros_like(diffuse)
    if correction:
        for _ in range(int(rng.integers(1, 3))):
            direction = np.array([*rng.uniform(-.8, .8, 2), 1.0], dtype=np.float32)
            direction /= np.linalg.norm(direction)
            half = direction + np.array([0, 0, 1], dtype=np.float32)
            half /= np.linalg.norm(half)
            lobe = np.maximum(normals @ half, 0) ** rng.uniform(40, 160)
            tint = rng.uniform(.85, 1.05, 3).astype(np.float32)
            specular += lobe[..., None] * rng.uniform(.08, .27) * tint
        specular = np.minimum(specular, .35)
    observed = np.minimum(diffuse + specular, 1)
    # Match the renderer's explicit unrecoverable-highlight policy.
    diffuse[observed.max(axis=-1) >= SATURATION_LINEAR] = observed[observed.max(axis=-1) >= SATURATION_LINEAR]
    protected = (x > -.25) & (x < .15) & (y > .2) & (y < .35)
    editable = (x * x + y * y < .93 ** 2) & ~protected
    def encode(a):
        return np.round(np.clip(linear_to_srgb(a), 0, 1) * 255).astype(np.uint8)
    source, target = encode(observed), encode(diffuse)
    target[~editable] = source[~editable]
    return source, target, editable, protected


def create_pairs(output, size=128, counts=(48, 12, 12), seed=32000):
    if size < 32 or size > 512 or size % 8 or any(n < 3 for n in counts) or len(counts) != 3:
        raise ValueError("Size must be 32..512/multiple of 8; each split needs >= 3 scenes.")
    if output.exists() and any(output.iterdir()):
        raise ValueError("Fixture output must be new or empty.")
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    index = 0
    for split, count in zip(("train", "validation", "test"), counts, strict=True):
        for local in range(count):
            correction = local % 3 != 0
            source, target, editable, protected = scene(seed + index, size, correction)
            sample = f"scene-{index:04d}"
            for name, array in (("source", source), ("target", target), ("editable", editable.astype(np.uint8) * 255),
                                ("protected", protected.astype(np.uint8) * 255)):
                Image.fromarray(array).save(output / f"{sample}-{name}.png")
            rows.append({"id": sample, "image": f"{sample}-source.png", "target": f"{sample}-target.png",
                         "editable_mask": f"{sample}-editable.png", "protected_mask": f"{sample}-protected.png",
                         "subject_id": sample, "session_id": sample, "split": split,
                         "annotation_kind": "synthetic", "pair_kind": "correction" if correction else "identity"})
            index += 1
    data = {"format_version": 1, "task": "mattifier", "generator": {"seed": seed, "size": size, "version": 1},
            "dataset": {"id": "procedural-specular-engineering-v1", "source": "training/mattifier_fixtures.py",
                        "license": "MIT (generated fixture)", "use_scope": "commercial-allowed",
                        "rights_note": "Generated curved patches, no photographs; no skin or professional-quality validation.",
                        "subject_groups_reviewed": True, "alignment_reviewed": True, "effect_isolation_reviewed": True},
            "samples": rows}
    path = output / "manifest.json"
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--size", type=int, default=128)
    args = parser.parse_args()
    print(create_pairs(args.output, args.size))
