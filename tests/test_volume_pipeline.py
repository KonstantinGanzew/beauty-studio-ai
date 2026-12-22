from threading import Event
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from beautystudio.imaging import composite, load_rgb, save_rgb
from beautystudio.photometric import render_rgb
from beautystudio.pipeline import RunOptions, run_pipeline
from beautystudio.volumes import VolumePrediction


@pytest.mark.parametrize('dtype', [np.uint8, np.uint16])
@pytest.mark.parametrize('strength', [0., .5, 1.])
def test_volume_mask_protection_and_photoshop_strength_are_applied_once(tmp_path, dtype, strength):
    source = np.full((48, 64, 3), [160, 130, 110], dtype=dtype)
    if dtype == np.uint16:
        source = source * 257 + 19
    save_rgb(tmp_path / 'input.png', source, None)
    fields = np.full((48, 64, 1), .2, np.float32)
    mask = np.zeros((48, 64), np.uint8)
    mask[8:40, 12:52] = 192
    protected = np.zeros_like(mask)
    protected[16:24, 22:42] = 255
    analysis = dict(detected_faces=1, accepted_faces=1, regions=[], rejected=[], at_capacity=False,
                    search_windows=1, search_limited=False, provider='test geometry')
    prediction = VolumePrediction(fields, mask, protected, analysis)
    engines = SimpleNamespace(volumes=SimpleNamespace(predict=lambda *a, **k: prediction),
                              heal=SimpleNamespace(provider='not loaded'))
    options = RunOptions(module='portrait_volumes', region='face', strength=strength, feather=0, photoshop_composite=True)
    report = run_pipeline(tmp_path, options, engines, Event(), lambda *args: None)
    result, _ = load_rgb(tmp_path / 'result.png')
    final_mask = np.array(Image.open(tmp_path / 'mask.png'))
    expected_mask = mask.copy()
    expected_mask[protected > 0] = 0
    assert np.array_equal(final_mask, expected_mask)
    effect = render_rgb(source, fields, 'dodge_burn', expected_mask > 0, protected > 0)
    opacity = int(strength * 255 + .5) / 255
    assert np.array_equal(result, composite(source, effect, expected_mask, opacity))
    assert report['outside_mask_max_error'] == report['protected_max_error'] == 0
    assert report['volume_analysis'] == analysis and report['effective_strength'] == opacity
    assert result.dtype == dtype and np.array_equal(result[expected_mask == 0], source[expected_mask == 0])
    assert bool(np.any(result != source)) == (strength > 0)


@pytest.mark.parametrize('incompatible', [{'skin_only': False}, {'protect_features': False}, {'region': 'body'},
                                         {'region': 'both'}, {'refine_skin': True}, {'detail_skin': True}])
def test_volume_incompatible_options_fail_before_model_execution(tmp_path, incompatible):
    options = RunOptions(**{'module': 'portrait_volumes', 'region': 'face', **incompatible})
    with pytest.raises(ValueError, match='Portrait Volumes'):
        run_pipeline(tmp_path, options, None, Event(), lambda *args: None)
    assert not list(tmp_path.iterdir())


def test_large_field_rendering_checks_cancellation_between_bands():
    source = np.full((600, 32, 3), 140, np.uint8)
    editable = np.ones(source.shape[:2], bool)
    calls = []
    def cancel():
        calls.append(True)
        if len(calls) == 2:
            raise RuntimeError('cancelled')
    with pytest.raises(RuntimeError, match='cancelled'):
        render_rgb(source, np.full((600, 32, 1), .1, np.float32), 'dodge_burn', editable, ~editable, checkpoint=cancel)
    assert len(calls) == 2 and np.all(source == 140)
