from threading import Event
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from beautystudio.imaging import composite, load_rgb, save_rgb
from beautystudio.pipeline import RunOptions, run_pipeline
from beautystudio.teeth import TeethPrediction
from beautystudio.whitening import whiten_teeth


def engines(probability, protected):
    report = dict(fallback=None, at_capacity=False, search_limited=False, detected_faces=1,
                  accepted_geometry=1, regions=[], search_windows=1, providers=['test'])
    return SimpleNamespace(teeth=SimpleNamespace(predict=lambda *a, **k: TeethPrediction(
        probability, protected, report)), heal=SimpleNamespace(provider='not loaded'))


@pytest.mark.parametrize('dtype', [np.uint8, np.uint16])
def test_white_teeth_uses_neural_mask_without_skin_gate_and_applies_strength_once(tmp_path, dtype):
    source = np.full((40, 50, 3), [160, 150, 100], dtype=dtype)
    if dtype == np.uint16:
        source *= 257
    save_rgb(tmp_path / 'input.png', source, None)
    probability = np.zeros((40, 50), np.float32)
    probability[10:30, 10:40] = .98
    probability[0:5] = .85
    protected = np.zeros((40, 50), np.uint8)
    protected[15:20, 15:20] = 255
    options = RunOptions(module='white_teeth', strength=.5, feather=0, protect_features=False)
    report = run_pipeline(tmp_path, options, engines(probability, protected), Event(), lambda *a: None)
    result, _ = load_rgb(tmp_path / 'result.png')
    mask = np.array(Image.open(tmp_path / 'mask.png'))
    assert np.array_equal(result, composite(source, whiten_teeth(source), mask, .5))
    assert np.array_equal(result[mask == 0], source[mask == 0])
    assert np.any(result[mask > 0] != source[mask > 0])
    assert report['masked_pixels'] == 575 and report['face_analysis']['enabled']
    assert report['outside_mask_max_error'] == report['protected_max_error'] == 0
    assert result.dtype == dtype


def test_white_teeth_empty_mask_and_incompatible_refiner_stop_before_writing_result(tmp_path):
    save_rgb(tmp_path / 'input.png', np.full((20, 20, 3), 140, np.uint8), None)
    fake = engines(np.zeros((20, 20), np.float32), np.zeros((20, 20), np.uint8))
    with pytest.raises(ValueError, match='Зубы не выделены'):
        run_pipeline(tmp_path, RunOptions(module='white_teeth'), fake, Event(), lambda *a: None)
    with pytest.raises(ValueError, match='Уточнение кожи'):
        run_pipeline(tmp_path, RunOptions(module='white_teeth', refine_skin=True), fake, Event(), lambda *a: None)
    assert not (tmp_path / 'result.png').exists()
