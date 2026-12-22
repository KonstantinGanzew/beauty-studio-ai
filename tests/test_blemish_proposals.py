"""Proposal masks are suggestions; they must never alter the source photograph."""
import hashlib
import json
from threading import Event
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np
import pytest
from PIL import Image
from pydantic import ValidationError

from beautystudio.blemish_proposals import BlemishProposalEngine
from beautystudio.engines import Cancelled
from beautystudio.faces import FaceProtection
from beautystudio.imaging import as_rgb8, load_rgb, save_rgb
from beautystudio.pipeline import RunOptions, run_pipeline
from scripts import install_blemish_proposals as installer


class PixelModel:
    def __init__(self):
        self.calls = 0
        self.card = {"sha256": "test double"}
        self.fallback = None
        self.session = SimpleNamespace(get_providers=lambda: ["test double"])

    def predict(self, rgb):
        assert rgb.shape == (768, 768, 3) and rgb.dtype == np.uint8
        self.calls += 1
        return rgb[..., 0].astype(np.float32) / 255


def test_native_overlap_preserves_coordinates_and_rgb16_source():
    source = np.random.default_rng(42).integers(0, 65536, (851, 1231, 3), dtype=np.uint16)
    original = source.copy()
    skin = np.full(source.shape[:2], 255, np.uint8)
    skin[40:100, 500:600] = 0
    model = PixelModel()
    scores, report = BlemishProposalEngine(model).predict(source, skin)
    expected = as_rgb8(source)[..., 0].astype(np.float32) / 255
    expected[skin == 0] = 0
    np.testing.assert_allclose(scores, expected, atol=2e-7, rtol=0)
    assert np.array_equal(source, original)
    assert model.calls == report["tiles"] == 4
    assert report["review_required"] and report["ground_truth"] is False


def test_empty_skin_skips_model_and_cancellation_stops_between_windows():
    source = np.full((800, 1400, 3), 255, np.uint8)
    skin = np.zeros(source.shape[:2], np.uint8)
    model = PixelModel()
    engine = BlemishProposalEngine(model)
    scores, report = engine.predict(source, skin)
    assert not scores.any() and report["tiles"] == model.calls == 0
    skin[:] = 255

    def checkpoint():
        if model.calls:
            raise Cancelled()

    with pytest.raises(Cancelled):
        engine.predict(source, skin, checkpoint)
    assert model.calls == 1


def test_extreme_panorama_is_rejected_before_model_work():
    model = PixelModel()
    with pytest.raises(ValueError, match="Слишком много"):
        BlemishProposalEngine(model).predict(np.zeros((1, 400000, 3), np.uint8),
                                             np.ones((1, 400000), np.uint8))
    assert model.calls == 0


def engines_for(source, probability):
    confidence = np.zeros(source.shape[:2], np.float32)
    confidence[:, :source.shape[1] // 2] = 1
    protected = np.zeros(source.shape[:2], np.uint8)
    protected[3:7, 3:7] = 255
    return SimpleNamespace(
        skin=SimpleNamespace(predict=lambda *args: confidence),
        faces=SimpleNamespace(protect=lambda *args: FaceProtection(protected, 1, 1, 0, False, [])),
        proposals=SimpleNamespace(predict=lambda *args: (probability, {
            "fallback": None, "review_required": True, "ground_truth": False})),
        heal=SimpleNamespace(provider="must not execute"))


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16])
def test_pipeline_only_creates_mask_and_preserves_every_source_sample(tmp_path, dtype):
    source = np.random.default_rng(12).integers(0, np.iinfo(dtype).max + 1, (20, 30, 3), dtype=dtype)
    save_rgb(tmp_path / "input.png", source, None)
    scores = np.zeros(source.shape[:2], np.float32)
    scores[2:10, 2:20] = .8
    report = run_pipeline(tmp_path, RunOptions(module="defect_mask", feather=0),
                          engines_for(source, scores), Event(), lambda *args: None)
    for name in ("effect.png", "result.png"):
        actual, _ = load_rgb(tmp_path / name)
        assert np.array_equal(actual, source) and actual.dtype == dtype
    expected = np.zeros_like(scores, np.uint8)
    expected[2:10, 2:15] = 255
    expected[3:7, 3:7] = 0
    assert np.array_equal(np.array(Image.open(tmp_path / "mask.png")), expected)
    assert report["image_unchanged"] and report["protected_max_error"] == 0
    assert report["proposal_analysis"]["review_required"]


def test_empty_proposals_create_no_result(tmp_path):
    source = np.zeros((20, 30, 3), np.uint8)
    save_rgb(tmp_path / "input.png", source, None)
    with pytest.raises(ValueError, match="предложений не осталось"):
        run_pipeline(tmp_path, RunOptions(module="defect_mask", feather=0),
                     engines_for(source, np.zeros((20, 30), np.float32)), Event(), lambda *args: None)
    assert not (tmp_path / "effect.png").exists()


@pytest.mark.parametrize("flag", ["skin_only", "protect_features"])
def test_proposals_cannot_disable_skin_or_feature_guards(tmp_path, flag):
    with pytest.raises(ValueError):
        run_pipeline(tmp_path, RunOptions(module="defect_mask", **{flag: False}),
                     None, Event(), lambda *args: None)


@pytest.mark.parametrize("threshold", [0, 1, float("nan"), float("inf")])
def test_invalid_proposal_threshold_rejected(threshold):
    with pytest.raises(ValidationError):
        RunOptions(module="defect_mask", proposal_threshold=threshold)


@pytest.fixture
def small_bundle(tmp_path, monkeypatch):
    members = {name: b"fixture" for name in installer.FILES}
    members.update({"model-card.json": b"{}", "ATTRIBUTION.json": json.dumps({
        "purpose": "editable-region-proposals-only", "review_required": True}).encode()})
    monkeypatch.setattr(installer, "FILES", {name: (len(members[name]), hashlib.sha256(members[name]).hexdigest())
                                           for name in installer.FILES})
    monkeypatch.setattr(installer, "BlemishCandidate", lambda *args: SimpleNamespace(session=None))

    def build(changes=None, extra=None):
        path = tmp_path / "bundle.zip"
        with ZipFile(path, "w") as archive:
            for name, value in (members | (changes or {})).items():
                archive.writestr(name, value)
            if extra:
                archive.writestr(*extra)
        return path
    return build


@pytest.mark.parametrize("problem", ["traversal", "duplicate", "tamper", "review"])
def test_installer_rejects_bad_bundle_and_cleans_only_own_staging(tmp_path, small_bundle, problem):
    if problem == "traversal":
        archive = small_bundle(extra=("../outside.txt", b"bad"))
    elif problem == "duplicate":
        with pytest.warns(UserWarning):
            archive = small_bundle(extra=("model-card.json", b"{}"))
    elif problem == "tamper":
        archive = small_bundle({installer.MODEL_FILENAME: b"changed"})
    else:
        archive = small_bundle({"ATTRIBUTION.json": b"{}"})
    destination = tmp_path / "installed"
    with pytest.raises(ValueError):
        installer.install(archive, destination)
    assert not destination.exists() and not (tmp_path.parent / "outside.txt").exists()
    assert not list(tmp_path.glob("proposal-install-*"))


def test_installer_is_idempotent_and_preserves_different_existing_files(tmp_path, small_bundle):
    archive = small_bundle()
    destination = tmp_path / "installed"
    installer.install(archive, destination)
    installer.install(archive, destination)
    marker = destination / "model-card.json"
    marker.write_bytes(b"user file")
    with pytest.raises(ValueError, match="Existing proposal directory differs"):
        installer.install(archive, destination)
    assert marker.read_bytes() == b"user file"
    assert not list(tmp_path.glob("proposal-install-*"))
