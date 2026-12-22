"""Create a fixed native self-supervised repair corpus from already licensed portraits."""
import hashlib
import json
import shutil

import numpy as np
from PIL import Image

from beautystudio.model_store import ROOT, digest
from training.data import local_path, read_rgb
from training.repair_data import interior, make_holes

SOURCE = ROOT / "data/local/photometric-portraits-v2/manifest.json"
SOURCE_SHA = "cfaeacb0a57ddcdfe8c60d4e6c1e7c630feb3034b216900dcaa9ed971dabac66"
OUTPUT = ROOT / "data/local/native-repair-v1"
PLAN = ROOT / "data/examples/native-repair-data-plan-v1.json"


def prepare():
    assert digest(SOURCE) == SOURCE_SHA
    manifest = json.loads(SOURCE.read_text(encoding="utf-8"))
    assert manifest["complete"]
    # Test metadata is used only to check disjoint subject IDs. Its image files are not opened.
    groups = {split: {row["subject_id"] for row in manifest["samples"] if row["split"] == split}
              for split in ("train", "val", "test")}
    assert len(groups["train"]) == 512 and len(groups["val"]) == 32
    assert not (groups["train"] & groups["val"] or groups["train"] & groups["test"] or groups["val"] & groups["test"])
    rows = [row for row in manifest["samples"] if row["split"] in ("train", "val")]
    plan = {"protocol": "native-masked-repair-data-v1", "source_manifest_sha256": SOURCE_SHA,
            "source": SOURCE.relative_to(ROOT).as_posix(), "photos": 544, "patches_per_photo": 2,
            "native_patch_size": {"train": 256, "val": 512}, "training_crop_size": 128,
            "validation_radii": [3, 6, 12], "validation_holes": 3,
            "selection": "Seeded source annotation class 2 eroded by 13px, one patch center drawn twice without quality/model-output selection. Crops may overlap.",
            "target": "Original native RGB8 pixels, unmodified except lossless crop. Missing RGB is excluded inside the network graph.",
            "annotation_scope": "Published facial skin labels restrict random holes, not cosmetic defect labels. Existing defects remain legitimate original pixels.",
            "seed_namespace": "beauty-native-repair-v1:", "reserved_test_images_opened": False,
            "professional_targets": False, "dataset": manifest["dataset"],
            "code_sha256": {name: digest(ROOT / name) for name in ("scripts/prepare_local_repair.py", "training/repair_data.py")}}
    if PLAN.exists():
        if json.loads(PLAN.read_text(encoding="utf-8")) != plan:
            raise ValueError("Existing data plan differs.")
    else:
        with PLAN.open("x", encoding="utf-8") as stream:
            json.dump(plan, stream, indent=2)
    OUTPUT.mkdir(parents=True, exist_ok=False)
    for language in ("en", "ru"):
        shutil.copyfile(SOURCE.parent / f"EasyPortrait-{language}.pdf", OUTPUT / f"EasyPortrait-{language}.pdf")
    result = {"plan_sha256": digest(PLAN), "complete": False, "samples": [], "professional_targets": False,
              "reserved_test_images_opened": False, "dataset": manifest["dataset"],
              "license_files": [{"path": f"EasyPortrait-{language}.pdf", "sha256": digest(OUTPUT / f"EasyPortrait-{language}.pdf")}
                                for language in ("en", "ru")]}
    for index, row in enumerate(rows):
        image_path, label_path = local_path(SOURCE.parent, row["image"]), local_path(SOURCE.parent, row["annotation"])
        assert digest(image_path) == row["image_sha256"] and digest(label_path) == row["annotation_sha256"]
        rgb = read_rgb(image_path)
        skin = np.asarray(Image.open(label_path)) == 2
        valid = interior(skin, border=256)
        centers = np.argwhere(valid)
        if not len(centers):
            raise ValueError("No valid center in " + row["id"])
        seed = int.from_bytes(hashlib.sha256((plan["seed_namespace"] + row["id"]).encode()).digest()[:8], "little")
        rng = np.random.default_rng(seed)
        side = plan["native_patch_size"][row["split"]]
        for variant in range(2):
            y, x = (int(value) for value in centers[int(rng.integers(len(centers)))])
            y, x = y - side // 2, x - side // 2
            target, area = rgb[y:y + side, x:x + side].copy(), skin[y:y + side, x:x + side].copy()
            assert target.shape == (side, side, 3)
            identifier = row["id"] + f"-{variant}"
            folder = OUTPUT / identifier
            folder.mkdir()
            Image.fromarray(target).save(folder / "target.png")
            Image.fromarray(area.astype(np.uint8) * 255).save(folder / "skin.png")
            sample = {"id": identifier, "subject_id": row["subject_id"], "split": row["split"],
                      "source_id": row["id"], "source_image_sha256": row["image_sha256"], "source_annotation_sha256": row["annotation_sha256"],
                      "origin_xy": [x, y], "size": side, "resized": False,
                      "target": identifier + "/target.png", "target_sha256": digest(folder / "target.png"),
                      "skin": identifier + "/skin.png", "skin_sha256": digest(folder / "skin.png")}
            if row["split"] == "val":
                for radius in plan["validation_radii"]:
                    holes, metadata = make_holes(area, np.random.default_rng(seed + variant), radius)
                    assert len(metadata["centers_xy"]) == plan["validation_holes"]
                    path = folder / f"holes-{radius}.png"
                    Image.fromarray(holes.astype(np.uint8) * 255).save(path)
                    sample.setdefault("cases", []).append({"radius": radius, "mask": identifier + f"/holes-{radius}.png",
                                                           "mask_sha256": digest(path), **metadata})
            result["samples"].append(sample)
        if index % 64 == 0:
            print(json.dumps({"photos_prepared": index + 1}), flush=True)
    result["complete"] = True
    (OUTPUT / "manifest.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({"completed": True, "patches": len(result["samples"]), "manifest_sha256": digest(OUTPUT / "manifest.json"),
                      "plan_sha256": digest(PLAN)}))


if __name__ == "__main__":
    prepare()
