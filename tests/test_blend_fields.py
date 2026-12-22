import numpy as np
import pytest

from beautystudio.photometric import LUMA, render_linear, render_rgb, srgb_to_linear
from training.blend_fields import BlendRegion, crop_boxes, expand_regions, project_fields


def test_neutral_blend_and_empty_mask_are_exact_identity_fields():
    source = np.random.default_rng(16).random((512, 512, 3), dtype=np.float32)
    fields, _ = project_fields(source, np.full_like(source, .5), np.ones((108, 139), bool))
    assert all(not field.any() for field in fields.values())
    fields, _ = project_fields(source, np.full_like(source, .8), np.zeros((108, 139), bool))
    assert all(not field.any() for field in fields.values())


def test_projection_removes_spatially_uniform_bias_and_bounds_both_channels():
    source = np.full((512, 512, 3), .5, np.float32)
    blend = np.broadcast_to(np.array([.8, .2, .4], np.float32), source.shape).copy()
    fields, record = project_fields(source, blend, np.ones((400, 600), bool))
    assert all(np.abs(field).max() < 1e-4 for field in fields.values())
    assert abs(record["dodge_burn"]["removed_mean_stops"][0]) > .01
    blend[:, :256] = [1, 0, 1]
    fields, _ = project_fields(source, blend, np.ones((400, 600), bool))
    assert np.abs(fields["dodge_burn"]).max() <= .5
    assert np.abs(fields["skin_tone"]).max() <= .150001
    assert np.ptp(fields["dodge_burn"]) > .01


def test_overlaps_are_order_invariant_and_duplicates_do_not_amplify_taper():
    first = BlendRegion((10, 20, 150, 180), {"dodge_burn": np.full((64, 64, 1), .2, np.float32)}, {})
    second = BlendRegion((80, 60, 200, 190), {"dodge_burn": np.full((64, 64, 1), -.3, np.float32)}, {})
    a, mask = expand_regions([first, second], (200, 220), "dodge_burn")
    b, _ = expand_regions([second, first], (200, 220), "dodge_burn")
    np.testing.assert_array_equal(a, b)
    solo, _ = expand_regions([first], (200, 220), "dodge_burn")
    duplicate, _ = expand_regions([first, first], (200, 220), "dodge_burn")
    np.testing.assert_array_equal(solo, duplicate)
    assert not a[~mask].any() and not mask[0].any() and not mask[:, 0].any()
    assert a.min() >= -.300001 and a.max() <= .200001


def test_projected_operators_separate_luminance_and_chromatic_ratios():
    rng = np.random.default_rng(42)
    source = rng.uniform(.03, .7, (64, 64, 3)).astype(np.float32)
    light = rng.uniform(-.4, .4, (64, 64, 1)).astype(np.float32)
    tone = rng.uniform(-.15, .15, (64, 64, 2)).astype(np.float32)
    exposed = render_linear(source, light, "dodge_burn")
    colored = render_linear(source, tone, "skin_tone")
    np.testing.assert_allclose(exposed[..., 0] / exposed[..., 1], source[..., 0] / source[..., 1], rtol=2e-6)
    np.testing.assert_allclose((colored * LUMA).sum(-1), (source * LUMA).sum(-1), atol=1e-7)


def test_native_rgb16_retains_outside_and_protected_pixels():
    source = np.random.default_rng(42).integers(0, 65536, (101, 137, 3), dtype=np.uint16)
    editable = np.zeros(source.shape[:2], bool)
    editable[10:90, 10:120] = True
    protected = np.zeros_like(editable)
    protected[30:50, 20:70] = True
    for module, channels in (("skin_tone", 2), ("dodge_burn", 1)):
        result = render_rgb(source, np.full((*editable.shape, channels), .1, np.float32),
                            module, editable, protected)
        assert np.array_equal(result[~editable | protected], source[~editable | protected])
        assert np.any(result[editable & ~protected] % 257 != 0)
        assert np.isfinite(srgb_to_linear(result / 65535)).all()


def test_crop_geometry_excludes_tiny_faces_and_rejects_nonfinite():
    regions = [{"bounds_xyxy": [0, 0, 100, 150]}, {"bounds_xyxy": [50, 50, 90, 90]}]
    assert crop_boxes((200, 200), regions) == [(0, 0, 163, 188)]
    with pytest.raises(ValueError):
        crop_boxes((200, 200), [{"bounds_xyxy": [0, 0, np.nan, 200]}])
    with pytest.raises(ValueError):
        expand_regions([BlendRegion((-1, 0, 90, 90), {}, {})], (100, 100), "skin_tone")
