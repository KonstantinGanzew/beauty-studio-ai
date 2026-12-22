import hashlib
import json
import uuid

import numpy as np
import pytest
from PIL import Image

from beautystudio.model_store import digest
from scripts.evaluate_blend_response import response_ratio, summarize_trials
from scripts.summarize_photometric_pretraining import component_check
from training.acquire_photometric_portraits import select_subjects, verify_excluded_pixels
from training.photometric_pairs import build, corrupt, prepare_crop


def metadata():
    return [{"image_name": str(uuid.UUID(int=index + 1)), "user_id": f"subject-{index // 2}",
             "set": ("train", "val", "test")[index // 8]} for index in range(24)]


def test_official_subject_selection_is_stable_disjoint_and_excludes_prior_evaluation():
    rows = metadata()
    excluded = {"subject-1", "subject-5", "subject-9"}
    first, groups = select_subjects(rows, excluded, {"train": 3, "val": 3, "test": 3})
    second, _ = select_subjects(rows[::-1], excluded, {"train": 3, "val": 3, "test": 3})
    assert first == second and groups == 12
    assert len({row["user_id"] for row in first}) == 9
    assert not excluded.intersection(row["user_id"] for row in first)
    rows[-1]["user_id"] = rows[0]["user_id"]
    with pytest.raises(ValueError, match="overlap"):
        select_subjects(rows, excluded, {"train": 1})


def test_acquisition_fails_if_quota_requires_subject_reuse():
    with pytest.raises(ValueError, match="Not enough"):
        select_subjects(metadata(), set(), {"train": 5})


def test_prior_evaluation_pixel_duplicates_rejected_even_with_different_subject_ids(tmp_path):
    rgb = np.full((16, 20, 3), 127, np.uint8)
    photo = tmp_path / "prior.png"
    Image.fromarray(rgb).save(photo)
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"samples": [{"image": photo.name, "image_sha256": digest(photo),
                                                 "subject_id": "old-id"}]}))
    selected = {"samples": [{"subject_id": "new-id", "pixel_sha256": hashlib.sha256(
        str(rgb.shape).encode() + rgb.tobytes()).hexdigest()}]}
    with pytest.raises(ValueError, match="duplicates pixels"):
        verify_excluded_pixels(selected, [manifest])
    assert verify_excluded_pixels({"samples": []}, [manifest])["prior_evaluation_images_checked"] == 1


@pytest.mark.parametrize("module", ["skin_tone", "dodge_burn"])
def test_corruptions_preserve_protected_pixels_are_deterministic_and_signed(module):
    rng = np.random.default_rng(42)
    target = rng.integers(70, 190, (192, 192, 3), dtype=np.uint8)
    editable = np.zeros((192, 192), bool)
    editable[20:172, 20:172] = True
    editable[85:100, 85:100] = False
    positive, info = corrupt(target, editable, module, 16, 1)
    negative, negative_info = corrupt(target, editable, module, 16, -1)
    repeated, repeated_info = corrupt(target, editable, module, 16, 1)
    assert np.array_equal(repeated, positive) and info == repeated_info
    assert np.array_equal(positive[~editable], target[~editable])
    assert np.array_equal(negative[~editable], target[~editable])
    assert not np.array_equal(positive, target) and not np.array_equal(negative, target)
    assert np.allclose(info["blobs"][0]["peak_stops"], -np.array(negative_info["blobs"][0]["peak_stops"]))
    if module == "dodge_burn":
        assert np.all(positive >= target) and np.all(negative <= target)
    else:
        assert np.max(np.abs(positive.astype(int) - target.astype(int))) < 20


def test_crop_excludes_non_skin_and_preserves_aspect_ratio_with_padding():
    image = np.full((300, 240, 3), 127, np.uint8)
    labels = np.zeros((300, 240), np.uint8)
    labels[20:295, 15:235] = 2
    labels[100:120, 45:80] = 5
    crop, editable, protected, geometry = prepare_crop(image, labels, 256)
    assert crop.shape == (256, 256, 3) and np.array_equal(protected, ~editable)
    assert not editable[-1].any() and not editable[:, -1].any()
    assert geometry["padded_side"] == 300 and geometry["facial_skin_only"]
    assert prepare_crop(image, np.zeros_like(labels)) is None


def test_zero_or_invalid_response_cannot_pass_component_check():
    for values in ((0, 0, 0), (1, 0, 0), (1, 1, np.nan), (1, 1, -1)):
        assert response_ratio(*values) is None
    assert response_ratio(.1, .2, .1) == .5
    invalid = {"adaptive_vs_frozen_ratio": None, "adaptive_error": 0, "frozen_error": 0}
    assert summarize_trials([invalid] * 16)["response_check"] == "fail"
    valid = {"adaptive_vs_frozen_ratio": .5, "adaptive_error": .1, "frozen_error": .2}
    assert summarize_trials([valid] * 8)["response_check"] == "pass"
    assert summarize_trials([valid] * 7 + [invalid] * 9)["response_check"] == "fail"


def test_photometric_component_check_requires_improvement_and_small_identity_changes():
    report = {"per_image": [{"pair_kind": "correction"}] * 16 + [{"pair_kind": "identity"}] * 8,
              "correction_target_error_before": .1, "correction_target_error_after": .05,
              "mean_identity_rgb_change": .2, "worst_identity_mean_rgb_change": .4,
              "outside_max_rgb_error": 0, "protected_max_rgb_error": 0,
              "task": "skin_tone", "split": "test", "model_sha256": "fixture"}
    assert component_check(report)["synthetic_component_check"] == "pass"
    assert component_check(report)["production_enabled"] is False
    for updates in ({"mean_identity_rgb_change": .6}, {"worst_identity_mean_rgb_change": 1.1},
                    {"correction_target_error_after": .099}, {"correction_target_error_before": 0},
                    {"correction_target_error_after": float("nan")}, {"protected_max_rgb_error": 1}):
        assert component_check({**report, **updates})["synthetic_component_check"] == "fail"


def test_real_photo_pair_protocol_keeps_synthetic_provenance_and_licenses(tmp_path):
    root = tmp_path / "acquired"
    root.mkdir()
    records = []
    rng = np.random.default_rng(42)
    for index, split in enumerate(("train", "val", "test")):
        image, mask = root / f"{index}.png", root / f"{index}-mask.png"
        photo = rng.integers(100, 160, (192, 192, 3), dtype=np.uint8)
        labels = np.zeros((192, 192), np.uint8)
        labels[12:180, 12:180] = 2
        labels[40:55, 60:80] = 5
        Image.fromarray(photo).save(image)
        Image.fromarray(labels).save(mask)
        records.append({"id": str(index), "image": image.name, "annotation": mask.name, "split": split,
                        "subject_id": f"fixture-{index}", "image_sha256": digest(image), "annotation_sha256": digest(mask)})
    manifest = root / "manifest.json"
    manifest.write_text(json.dumps({"complete": True, "protocol": {"name": "beauty-photometric-portraits-v1:"},
                                    "dataset": {"source": "generated test fixture", "license": "fixture", "rights_note": "test only"},
                                    "samples": records}))
    result = build(manifest, tmp_path / "pairs", "skin_tone", size=128)
    data = json.loads(result.read_text())
    assert len(data["samples"]) == 12 and data["dataset"]["professional_targets"] is False
    assert {row["annotation_kind"] for row in data["samples"]} == {"synthetic"}
    assert sum(row["pair_kind"] == "identity" for row in data["samples"]) == 3
    assert {row["split"] for row in data["samples"]} == {"train", "validation", "test"}
    assert all(digest(result.parent / asset["path"]) == asset["sha256"] for asset in data["dataset"]["license_files"])
    expanded_path = build(manifest, tmp_path / 'mixture', 'skin_tone', size=128, train_scales=[1, 2, 4])
    expanded = json.loads(expanded_path.read_text())
    assert len(expanded['samples']) == 15
    assert expanded['training_curriculum']['validation_and_test_protocol_unchanged']
    originals = {row['id']: row for row in data['samples']}
    for row in expanded['samples']:
        if row['split'] != 'train':
            old = originals[row['id']]
            assert row == old
            for key in ('image', 'target', 'editable_mask', 'protected_mask'):
                assert digest(expanded_path.parent / row[key]) == digest(result.parent / old[key])
    assert {row['corruption'].get('amplitude_scale', 1) for row in expanded['samples']
            if row['split'] == 'train' and row['corruption']} == {1, 2, 4}


@pytest.mark.parametrize('scale', [0, -1, 5, float('nan'), float('inf')])
def test_invalid_training_amplitude_rejected(scale):
    with pytest.raises(ValueError):
        corrupt(np.ones((128, 128, 3), np.uint8), np.ones((128, 128), bool), 'skin_tone', 42, 1, scale)
