import json
from pathlib import Path

import numpy as np
import pytest

from scripts.audit_highlight_models import metrics, write_html
from training.highlight_candidates import CANDIDATES, acquire, rearrange, tiled_prediction
from training.highlight_fields import FIELD_LIMIT, FRACTION_LIMIT, bound_fields, coarse_specular


def test_native_tiling_reconstructs_identity_without_seams():
    rng = np.random.default_rng(42)
    for shape in ((1, 7, 3), (33, 71, 3), (310, 417, 3)):
        source = rng.integers(0, 256, shape, dtype=np.uint8)
        predicted = tiled_prediction(lambda tile: tile.astype(np.float32) / 255, source, tile=128)
        assert np.array_equal(np.rint(predicted * 255).astype(np.uint8), source)


@pytest.mark.parametrize("value", [np.nan, 1.01, -.01])
def test_tiling_rejects_invalid_candidate_output(value):
    with pytest.raises(ValueError, match="Invalid tile"):
        tiled_prediction(lambda tile: np.full(tile.shape, value, np.float32),
                         np.zeros((64, 64, 3), np.uint8), tile=128)


def test_tiling_rejects_empty_and_unsupported_geometry():
    with pytest.raises(ValueError):
        tiled_prediction(None, np.zeros((0, 8, 3), np.uint8))
    with pytest.raises(ValueError):
        tiled_prediction(None, np.zeros((8, 8, 3), np.uint8), tile=192)


def test_tensor_rearrangements_preserve_named_coordinates():
    torch = pytest.importorskip("torch")
    x = torch.arange(2 * 6 * 4 * 5).reshape(2, 6, 4, 5)
    flat = rearrange(x, "b c h w -> b (h w) c")
    assert flat[1, 2 * 5 + 3, 4] == x[1, 4, 2, 3]
    assert torch.equal(rearrange(flat, "b (h w) c -> b c h w", h=4, w=5), x)
    heads = rearrange(x, "b (head c) h w -> b head c (h w)", head=3)
    assert heads[1, 2, 1, 2 * 5 + 3] == x[1, 5, 2, 3]
    assert torch.equal(rearrange(heads, "b head c (h w) -> b (head c) h w", h=4, w=5), x)
    flattened = rearrange(x, "b c h w -> b c (h w)")
    assert torch.equal(rearrange(flattened, "b c (h w) -> b c h w", h=4, w=5), x)
    with pytest.raises(ValueError, match="Unreviewed"):
        rearrange(x, "unknown pattern")


def test_acquisition_preserves_changed_existing_file(tmp_path):
    folder = tmp_path / "srnet"
    folder.mkdir()
    path = folder / "network.py"
    path.write_text("modified local file")
    with pytest.raises(ValueError, match="will not be overwritten"):
        acquire(tmp_path)
    assert path.read_text() == "modified local file"


def test_metric_distinguishes_color_shift_from_gradient_change():
    target = np.full((8, 8, 3), .5)
    result = metrics(target + .1, target)
    assert result["mae_255"] == pytest.approx(25.5)
    assert result["gradient_rmse_255"] == pytest.approx(0)
    assert result["psnr_db"] == pytest.approx(20)


def test_report_escapes_text_and_keeps_model_identity_controls_separate(tmp_path):
    metric = metrics(np.zeros((8, 8, 3)), np.ones((8, 8, 3)) * .1)
    report = {"paired": [{"id": "pair-000", "subset": "<script>alert(1)</script>",
                          "width": 8, "height": 8, "before": metric,
                          "predictions": {key: {"target_error": metric, "identity_error": metric}
                                          for key in CANDIDATES}}], "portraits": []}
    write_html(tmp_path, report)
    document = (tmp_path / "index.html").read_text(encoding="utf-8")
    assert "<script>alert" not in document and "&lt;script&gt;" in document
    assert "dhan-identity.png" in document and "srnet-identity.png" in document
    assert "SCIN.txt" not in document


def test_correction_averages_signed_residual_before_rectification():
    from beautystudio.photometric import linear_to_srgb, srgb_to_linear

    source = np.full((128, 128, 3), 128, np.uint8)
    linear = srgb_to_linear(source / 255)
    perturbation = np.zeros_like(linear)
    perturbation[::2] = .02
    perturbation[1::2] = -.02
    fields = coarse_specular(source, linear_to_srgb(linear + perturbation))
    assert fields.shape == (1, 3, 16, 16)
    assert np.abs(fields).max() < 1e-7
    assert coarse_specular(source, source / 255).max() == 0
    assert coarse_specular(source, np.zeros_like(linear)).max() == pytest.approx(FIELD_LIMIT)


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16])
def test_specular_bound_uses_native_source_and_render_preserves_protected_pixels(dtype):
    from beautystudio.photometric import render_rgb, srgb_to_linear

    rng = np.random.default_rng(16)
    source = rng.integers(0, np.iinfo(dtype).max + 1, (259, 73, 3), dtype=dtype)
    fields = np.full(source.shape, FIELD_LIMIT, np.float32)
    bound_fields(source, fields)
    cap = srgb_to_linear(source / np.iinfo(dtype).max) * FRACTION_LIMIT
    assert np.all(fields <= cap)
    editable = np.zeros(source.shape[:2], bool)
    editable[:, :40] = True
    protected = np.zeros_like(editable)
    protected[:15] = True
    result = render_rgb(source, fields, "mattifier", editable, protected)
    unchanged = ~editable | protected | (source.max(axis=-1) / np.iinfo(dtype).max >= .98)
    assert np.array_equal(source[unchanged], result[unchanged])
    assert result.dtype == source.dtype and np.all(result <= source)
    assert np.any(result[~unchanged] < source[~unchanged])
    if dtype == np.uint16:
        assert np.any(result[~unchanged] % 257 != 0)


def test_specular_field_rejects_nonfinite_negative_and_unaligned_inputs():
    source = np.ones((128, 128, 3), np.uint8)
    for bad in (-.01, np.nan, 1.01):
        with pytest.raises(ValueError):
            coarse_specular(source, np.full(source.shape, bad))
    with pytest.raises(ValueError):
        bound_fields(source, np.full(source.shape, -.01, np.float32))
    with pytest.raises(ValueError):
        bound_fields(source, np.zeros((128, 128, 1), np.float32))


def test_matched_comparison_refuses_different_reference_pixels(tmp_path):
    from PIL import Image

    from scripts.audit_highlight_fields import compare_raw_audit

    raw, fields = tmp_path / "raw", tmp_path / "fields"
    for folder in (raw, fields):
        (folder / "pair-000").mkdir(parents=True)
    image = np.full((8, 8, 3), 120, np.uint8)
    for folder in (raw, fields):
        for name in ("input", "target", "dhan", "dhan-identity"):
            Image.fromarray(image).save(folder / "pair-000" / (name + ".png"))
    weight_hash = CANDIDATES["dhan"]["files"]["model.pth"][1]
    (raw / "report.json").write_text(json.dumps({"protocol": "highlight-candidate-audit-v1",
                                                "models": {"dhan": {"weight_sha256": weight_hash}}}))
    zero = metrics(image / 255, image / 255)
    report = {"adapter": {"sha256": weight_hash},
              "paired": [{"id": "pair-000", "after": zero, "identity": zero}]}
    compared = compare_raw_audit(raw, fields, report)
    assert all(value == 0 for value in compared["macro_mae_255"].values())
    image[0, 0, 0] += 1
    Image.fromarray(image).save(raw / "pair-000/target.png")
    with pytest.raises(ValueError, match="different source/target"):
        compare_raw_audit(raw, fields, report)


@pytest.mark.models
def test_pinned_highlight_models_load_without_network_and_agree_across_devices():
    torch = pytest.importorskip("torch")
    from training.highlight_candidates import HighlightCandidate

    root = Path(__file__).resolve().parents[1] / "runs/highlight-audit-models"
    if not all((root / key / "model.pth").is_file() for key in CANDIDATES):
        pytest.skip("Optional research model weights not installed")
    torch.set_num_threads(2)
    image = np.random.default_rng(12).integers(0, 256, (128, 128, 3), dtype=np.uint8)
    for key in CANDIDATES:
        cpu = HighlightCandidate(key, root, "cpu")
        try:
            expected = cpu.predict(image)
            assert expected.shape == image.shape
            if torch.cuda.is_available():
                gpu = HighlightCandidate(key, root, "cuda")
                try:
                    actual = gpu.predict(image)
                    assert np.max(np.abs(actual - expected)) < 1e-3
                finally:
                    gpu.close()
        finally:
            cpu.close()
    # No registration in the application model manifest.
    manifest = json.loads((root.parents[1] / "models/manifest.json").read_text(encoding="utf-8"))
    assert "dhan" not in json.dumps(manifest).lower()


@pytest.mark.models
def test_highlight_auto_device_recovers_from_simulated_cuda_runtime_failure(monkeypatch):
    torch = pytest.importorskip("torch")
    from training.highlight_candidates import HighlightCandidate

    root = Path(__file__).resolve().parents[1] / "runs/highlight-audit-models"
    if not torch.cuda.is_available() or not (root / "dhan/model.pth").is_file():
        pytest.skip("Optional DHAN weights and CUDA required")
    candidate = HighlightCandidate("dhan", root, "auto")
    forward = candidate.model.forward
    calls = []

    def fail_once(tensor):
        calls.append(tensor.device.type)
        if len(calls) == 1:
            raise RuntimeError("simulated CUDA inference failure")
        return forward(tensor)

    monkeypatch.setattr(candidate.model, "forward", fail_once)
    try:
        result = candidate.predict(np.full((128, 128, 3), 120, np.uint8))
        assert result.shape == (128, 128, 3) and np.isfinite(result).all()
        assert calls == ["cuda", "cpu"] and candidate.device == "cpu"
        assert candidate.fallback == "CUDA -> CPU: RuntimeError"
    finally:
        candidate.close()
