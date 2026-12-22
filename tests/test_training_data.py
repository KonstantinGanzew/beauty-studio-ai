import json
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from training.data import validate_manifest
from training.fixtures import create_fixture
from training.import_coco import import_coco


def modify(path, update):
    data = json.loads(path.read_text(encoding="utf-8"))
    update(data)
    path.write_text(json.dumps(data), encoding="utf-8")


def test_dataset_rejects_person_and_decoded_pixel_leakage(tmp_path):
    path = create_fixture(tmp_path / "dataset")
    _, report = validate_manifest(path)
    assert report["samples"] == {"train": 2, "validation": 2, "test": 2}
    modify(path, lambda data: data["samples"][2].update(subject_id="synthetic-0"))
    with pytest.raises(ValueError, match="Split leakage"):
        validate_manifest(path)
    modify(path, lambda data: data["samples"][2].update(subject_id="synthetic-2", image="0-image.png"))
    with pytest.raises(ValueError, match="Duplicate image pixels"):
        validate_manifest(path)


@pytest.mark.parametrize("kind", ["overlap", "soft", "size"])
def test_dataset_rejects_ambiguous_masks(tmp_path, kind):
    path = create_fixture(tmp_path / "dataset")
    mask = np.array(Image.open(path.parent / "0-defect.png"))
    destination = path.parent / "0-protected.png"
    if kind == "soft":
        mask[0, 0] = 127
    if kind == "size":
        mask = mask[:32]
    Image.fromarray(mask).save(destination)
    with pytest.raises(ValueError, match="overlap|Only 0 and 255|aligned"):
        validate_manifest(path)


def test_dataset_rejects_unreviewed_groups_and_external_paths(tmp_path):
    path = create_fixture(tmp_path / "dataset")
    modify(path, lambda data: data["dataset"].update(subject_groups_reviewed=False))
    with pytest.raises(ValueError, match="Review subject"):
        validate_manifest(path)
    modify(path, lambda data: data["dataset"].update(subject_groups_reviewed=True))
    modify(path, lambda data: data["samples"][0].update(image="../outside.png"))
    with pytest.raises(ValueError, match="outside dataset"):
        validate_manifest(path)


def test_coco_import_keeps_moles_protected(tmp_path):
    source = create_fixture(tmp_path / "source")
    dataset = json.loads(source.read_text())
    info_path = tmp_path / "provenance.json"
    info_path.write_text(json.dumps(dataset["dataset"]))
    groups = tmp_path / "groups.csv"
    groups.write_text("file_name,subject_id,session_id,split\n" + "\n".join(
        f"{row['image']},{row['subject_id']},{row['session_id']},{row['split']}" for row in dataset["samples"]))
    coco = {"images": [], "annotations": [], "categories": [
        {"id": 1, "name": "acne"}, {"id": 2, "name": "nevus"}, {"id": 3, "name": "freckles"}]}
    for index, row in enumerate(dataset["samples"]):
        coco["images"].append({"id": index, "file_name": row["image"], "width": 64, "height": 64})
        for category, polygon in ((1, [12, 12, 20, 12, 20, 20, 12, 20]),
                                  (2, [40, 40, 44, 40, 44, 44, 40, 44])):
            coco["annotations"].append({"id": index * 2 + category, "image_id": index,
                                        "category_id": category, "segmentation": [polygon]})
    annotations = tmp_path / "annotations.json"
    annotations.write_text(json.dumps(coco))
    output = tmp_path / "imported"
    import_coco(SimpleNamespace(coco=annotations, images=source.parent, groups=groups,
                               provenance=info_path, output=output,
                               defect_classes=["acne"], protected_classes=["freckles", "nevus"]))
    assert np.array(Image.open(output / "sample-000000-protected.png"))[42, 42] == 255
    assert np.array(Image.open(output / "sample-000000-defect.png"))[42, 42] == 0
