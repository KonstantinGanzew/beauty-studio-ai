import json

import numpy as np
import pytest
from PIL import Image

torch = pytest.importorskip("torch", reason="Optional paired training tools")
pytestmark = pytest.mark.training


def test_pair_cache_is_byte_bounded_and_does_not_change_arrays(tmp_path):
    from training.paired_data import PairCache, read_pair
    from training.paired_smoke import create_pairs
    manifest = create_pairs(tmp_path / "data", "skin_tone")
    rows = json.loads(manifest.read_text())["samples"]
    cache = PairCache(manifest.parent, 1)
    cache.budget = 2 * 64 * 64 * 8
    for row in rows:
        actual = cache.read(row)
        assert all(np.array_equal(a, b) for a, b in zip(actual, read_pair(manifest.parent, row)))
        assert cache.bytes <= cache.budget
    assert len(cache.items) == 2 and rows[0]["id"] not in cache.items
    assert not cache.read(rows[-1])[0].flags.writeable
    disabled = PairCache(manifest.parent, 0)
    disabled.read(rows[0])
    assert disabled.bytes == 0 and not disabled.items


def test_license_assets_follow_exports_and_reject_tampering_or_escape(tmp_path):
    from beautystudio.model_store import digest
    from training.paired import copy_license_assets
    source, target = tmp_path / "source", tmp_path / "output"
    source.mkdir()
    target.mkdir()
    path = source / "license.txt"
    path.write_text("Fixture terms")
    info = {"license_files": [{"path": "license.txt", "sha256": digest(path)}]}
    copy_license_assets(info, source, target)
    assert (target / "license.txt").read_bytes() == path.read_bytes()
    path.write_text("Changed")
    with pytest.raises(ValueError, match="checksum"):
        copy_license_assets(info, source, target)
    info["license_files"][0]["path"] = "../escape.txt"
    with pytest.raises(ValueError, match="plain"):
        copy_license_assets(info, source, target)


def test_differentiable_renderer_matches_numpy_and_has_finite_gradients():
    import cv2

    from beautystudio.photometric import render_linear as numpy_render
    from training.field_network import render_linear
    rng = np.random.default_rng(11)
    source = rng.random((1, 3, 37, 41), dtype=np.float32)
    source[:, :, :2, :2] = 0
    for module, channels in (("skin_tone", 2), ("dodge_burn", 1), ("mattifier", 3)):
        grid = rng.uniform(-.4, .4, (1, channels, 5, 6)).astype(np.float32)
        if module == "mattifier":
            grid = np.abs(grid)
        coarse = torch.tensor(grid, requires_grad=True)
        actual = render_linear(torch.from_numpy(source), coarse, module)
        actual.sum().backward()
        assert torch.isfinite(coarse.grad).all()
        dense = cv2.resize(grid[0].transpose(1, 2, 0), (41, 37), interpolation=cv2.INTER_LINEAR)
        if dense.ndim == 2:
            dense = dense[..., None]
        expected = numpy_render(source[0].transpose(1, 2, 0), dense, module)
        # Separate float32 exp2/reduction kernels may differ by several ULPs.
        assert np.abs(actual.detach().numpy()[0].transpose(1, 2, 0) - expected).max() < 1e-6


def test_context_network_and_balanced_loss_have_finite_gradients_with_identity_controls():
    from training.field_network import ContextFieldNet
    from training.paired import field_loss
    torch.manual_seed(42)
    for module, channels in (("skin_tone", 2), ("dodge_burn", 1)):
        model = ContextFieldNet(module, limit=.2)
        inputs = torch.rand(3, 4, 64, 64)
        inputs[:, 3] = 1
        inputs[2, 3] = 0
        target = inputs[:, :3].clone()
        target[0, :, 20:40, 20:40] *= .9
        fields = model(inputs)
        assert fields.shape == (3, channels, 8, 8) and not fields.detach().any()
        loss = field_loss(inputs, target, fields, module, .005, balance_changes=True)
        loss.backward()
        assert torch.isfinite(loss) and loss > 0
        assert all(parameter.grad is None or torch.isfinite(parameter.grad).all() for parameter in model.parameters())
        assert model.output.weight.grad.abs().max() > 0


@pytest.mark.parametrize("architecture,loss,loss_tag", [
    ("context", "balanced", "balanced-changed-unchanged-v1"),
    ("pyramid", "field", "direct-photometric-field-v1"),
    ("local_contrast", "field", "direct-photometric-field-v1")])
def test_context_training_resume_export_preserves_architecture_and_rejects_mismatch(tmp_path, architecture, loss, loss_tag):
    from types import SimpleNamespace

    from training.field_inference import FieldCandidate
    from training.paired import export, train
    from training.paired_smoke import create_pairs
    manifest = create_pairs(tmp_path / "data", "skin_tone")
    args = SimpleNamespace(manifest=manifest, output=tmp_path / "run", device="cpu", epochs=2, steps=4,
                           batch_size=2, tile=64, threads=2, seed=42, lr=.001, smoothness=.005,
                           limit=.2, resume=None, context=architecture == "context", pyramid=architecture == "pyramid",
                           local_contrast=architecture == "local_contrast", loss=loss, cache_mib=1)
    train(args)
    args.epochs, args.resume = 3, args.output / "last.pt"
    best = train(args)
    card = export(SimpleNamespace(checkpoint=best, output=tmp_path / "onnx"))
    names = {"context": "retouch-field-context-v2", "pyramid": "retouch-field-pyramid-v3",
             "local_contrast": "retouch-field-local-contrast-v4"}
    assert card["architecture"] == names[architecture]
    assert card["training_loss"] == loss_tag
    assert card["onnx_max_absolute_error"] < 1e-5 and card["production_enabled"] is False
    assert card["beats_validation_identity_baseline"] == (card["validation"]["target_error_after"]
                                                          < card["validation"]["target_error_before"])
    candidate = FieldCandidate(tmp_path / "onnx")
    assert candidate.predict(np.full((1, 4, 64, 64), .5, np.float32)).shape == (1, 2, 8, 8)
    args.context = args.pyramid = args.local_contrast = False
    with pytest.raises(ValueError, match="identical"):
        train(args)


def test_paired_dataset_rejects_leakage_and_false_identity(tmp_path):
    from training.paired_data import validate_pairs
    from training.paired_smoke import create_pairs
    manifest = create_pairs(tmp_path / "data", "skin_tone")
    data, audit = validate_pairs(manifest)
    assert audit["identity_controls"] == {"train": 1, "validation": 1, "test": 1}
    original = manifest.read_text()
    data["dataset"]["alignment_reviewed"] = False
    manifest.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="alignment_reviewed"):
        validate_pairs(manifest)
    manifest.write_text(original)
    # A target reused in another split is leakage even if the input images differ.
    Image.open(manifest.parent / "0-target.png").save(manifest.parent / "2-target.png")
    with pytest.raises(ValueError, match="reused across splits"):
        validate_pairs(manifest)
    other = create_pairs(tmp_path / "other", "dodge_burn")
    target = np.array(Image.open(other.parent / "1-target.png"))
    target[0, 0, 0] += 1
    Image.fromarray(target).save(other.parent / "1-target.png")
    with pytest.raises(ValueError, match="Identity reference"):
        validate_pairs(other)


@pytest.mark.parametrize("module", ["skin_tone", "dodge_burn"])
def test_paired_cnn_train_resume_export_and_holdout(tmp_path, module):
    from training.paired_smoke import run
    report = run(tmp_path / module, module)
    assert report["target_error_after"] < report["target_error_before"]
    assert report["outside_max_rgb_error"] == report["protected_max_rgb_error"] == 0
    assert report["onnx_max_absolute_error"] < 1e-5
    assert report["production_enabled"] is False
