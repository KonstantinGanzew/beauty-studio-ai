import json

import numpy as np
import pytest

from beautystudio.photometric import SATURATION_LINEAR, render_linear, render_rgb
from training.field_inference import measure_pair, predict_fields
from training.mattifier_fixtures import create_pairs, scene
from training.paired_data import validate_pairs


def test_specular_subtraction_recovers_known_diffuse_and_preserves_texture():
    rng = np.random.default_rng(42)
    diffuse = rng.uniform(.12, .4, (47, 51, 3)).astype(np.float32)
    field = np.full(diffuse.shape, .07, dtype=np.float32)
    observed = diffuse + field
    result = render_linear(observed, field, "mattifier")
    np.testing.assert_allclose(result, diffuse, atol=3e-8, rtol=0)
    np.testing.assert_allclose(np.diff(result, axis=1), np.diff(observed, axis=1), atol=3e-8, rtol=0)
    bounded = render_linear(observed, np.ones_like(field), "mattifier")
    assert np.all(bounded >= observed * .199999)
    assert np.all(bounded <= observed)
    with pytest.raises(ValueError, match="nonnegative"):
        render_linear(observed, -field, "mattifier")


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16])
def test_mattifier_precision_protection_clipping_and_strength(dtype):
    maximum = np.iinfo(dtype).max
    source = np.full((300, 41, 3), round(maximum * .65), dtype=dtype)
    source[:5, :5, 0] = maximum
    source[5:10, :5, 2] = round(maximum * .99)
    if dtype == np.uint16:
        source[25:100, :, 1] += 13  # Native low bits, not an 8-bit expansion.
    field = np.full(source.shape, .08, dtype=np.float32)
    editable = np.zeros(source.shape[:2], dtype=bool)
    editable[:270, :35] = True
    protected = np.zeros_like(editable)
    protected[30:40, 10:20] = True
    result = render_rgb(source, field, "mattifier", editable, protected)
    assert result.dtype == source.dtype
    assert np.array_equal(result[~editable | protected], source[~editable | protected])
    assert np.array_equal(result[:10, :5], source[:10, :5])
    assert (result[100:120, :20] < source[100:120, :20]).all()
    assert np.array_equal(render_rgb(source, field, "mattifier", editable, protected, 0), source)
    half = render_rgb(source, field, "mattifier", editable, protected, .5)
    assert np.all((half >= result) & (half <= source))


def test_near_clipped_float_pixels_are_exactly_unchanged():
    source = np.full((2, 2, 3), .3, dtype=np.float32)
    source[0, 0, 1] = SATURATION_LINEAR
    result = render_linear(source, np.full_like(source, .2), "mattifier")
    assert np.array_equal(result[0, 0], source[0, 0])
    assert not np.array_equal(result[1, 1], source[1, 1])


def test_generated_dataset_controls_and_physical_order(tmp_path):
    path = create_pairs(tmp_path / "data", size=64, counts=(6, 3, 3))
    data, audit = validate_pairs(path)
    assert data["task"] == "mattifier"
    assert audit["identity_controls"] == {"train": 2, "validation": 1, "test": 1}
    for correction in (False, True):
        source, target, editable, protected = scene(32001, 64, correction)
        assert np.all(source >= target)
        assert np.array_equal(source[~editable | protected], target[~editable | protected])
        assert np.array_equal(source, target) is (not correction)
    data["samples"][-1]["subject_id"] = data["samples"][0]["subject_id"]
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="leakage"):
        validate_pairs(path)


def test_tiled_mattifier_contract_and_metrics():
    source, target, editable, protected = scene(32002, 128, True)
    def predictor(x):
        return np.full((1, 3, 8, 8), .04, dtype=np.float32)
    field = predict_fields(predictor, source, editable, 64, "mattifier", .35)
    np.testing.assert_allclose(field[editable], .04, atol=1e-8, rtol=0)
    metrics, _ = measure_pair(source, target, editable, protected, field, "mattifier", "correction")
    assert metrics["max_float_brightening"] == metrics["saturated_max_rgb_error"] == 0
    assert metrics["outside_max_rgb_error"] == metrics["protected_max_rgb_error"] == 0
    with pytest.raises(ValueError, match="contract"):
        predict_fields(lambda x: -predictor(x), source, editable, 64, "mattifier", .35)


@pytest.mark.training
def test_mattifier_training_resume_export_and_card_units(tmp_path):
    from types import SimpleNamespace

    torch = pytest.importorskip("torch")
    from training.field_inference import FieldCandidate
    from training.paired import export, train
    manifest = create_pairs(tmp_path / "data", size=64, counts=(3, 3, 3))
    args = SimpleNamespace(manifest=manifest, output=tmp_path / "continuous", device="cpu",
                           epochs=2, steps=2, batch_size=2, tile=64, threads=2, seed=5,
                           lr=.001, smoothness=.005, limit=None, resume=None)
    train(args)
    args.output, args.epochs = tmp_path / "resumed", 1
    train(args)
    args.epochs, args.resume = 2, args.output / "last.pt"
    train(args)
    a = torch.load(tmp_path / "continuous/last.pt", weights_only=True)
    b = torch.load(tmp_path / "resumed/last.pt", weights_only=True)
    assert a["history"] == b["history"]
    assert all(torch.equal(value, b["state_dict"][key]) for key, value in a["state_dict"].items())
    model_dir = tmp_path / "export"
    card = export(SimpleNamespace(checkpoint=args.output / "best.pt", output=model_dir))
    assert card["field_limit_linear_rgb"] == .35 and "field_limit_stops" not in card
    candidate = FieldCandidate(model_dir)
    candidate.dataset(manifest)
    prediction = candidate.predict(np.full((1, 4, 64, 64), .5, dtype=np.float32))
    assert np.isfinite(prediction).all() and prediction.min() >= 0 and prediction.max() <= .35
    assert card["production_enabled"] is False
    card["output"]["units"] = "stops"
    (model_dir / "model-card.json").write_text(json.dumps(card))
    with pytest.raises(ValueError, match="Invalid field"):
        FieldCandidate(model_dir)
