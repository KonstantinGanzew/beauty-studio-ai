from threading import Event
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from beautystudio.engines import Cancelled, Engines, checkpoint
from beautystudio.pipeline import RunOptions, run_pipeline
from beautystudio.skin_detail import FaceSkinEngine
from tests.test_pipeline import fake_engines, fixture


def parser_model():
    probabilities = np.zeros((8, 8, 8), np.float32)
    probabilities[..., 0] = 1
    probabilities[1:4, 1:4, 0] = .05
    probabilities[1:4, 1:4, 1] = .95
    probabilities[5:, 5:, 7] = .99  # Tooth class must not be used as facial skin.
    return SimpleNamespace(probabilities=lambda source: probabilities,
                           session=SimpleNamespace(get_providers=lambda: ['test']),
                           fallback=None, card={'sha256': 'fixture'})


def test_face_and_body_are_separate_and_body_pixels_cannot_be_removed_by_face_model():
    calls = []
    body = np.zeros((8, 8), np.float32)
    body[4:, :2] = .99
    def body_predict(source, region):
        calls.append(region)
        return body
    engine = FaceSkinEngine(parser_model(), SimpleNamespace(predict=body_predict))
    source = np.zeros((8, 8, 3), np.uint8)
    face, _ = engine.predict(source, 'face')
    assert calls == [] and np.all(face[5:, 5:] == 0)
    combined, report = engine.predict(source, 'both')
    assert calls == ['body'] and np.array_equal(combined, np.maximum(face, body))
    assert np.all(combined[body >= .55] >= .55) and report['body_provider'] == 'MediaPipe CPU'
    with pytest.raises(ValueError):
        engine.predict(source, 'body')


def test_detailed_face_skin_cancellation_precedes_inference():
    cancel = Event()
    cancel.set()
    engine = FaceSkinEngine(None, None)
    with pytest.raises(Cancelled):
        engine.predict(np.zeros((8, 8, 3), np.uint8), checkpoint=lambda: checkpoint(cancel))


@pytest.mark.parametrize('module', ['skin_mask', 'heal'])
def test_detailed_mask_flows_through_selection_and_protection(tmp_path, module):
    fixture(tmp_path)
    engines = fake_engines()
    candidate = np.ones((100, 100), np.float32)
    candidate[:, 52:] = 0
    engines.face_skin = SimpleNamespace(predict=lambda *args: (candidate, {
        'enabled': True, 'fallback': None, 'providers': ['test'], 'body_provider': 'MediaPipe CPU'}))
    report = run_pipeline(tmp_path, RunOptions(module=module, detail_skin=True, feather=0),
                          engines, Event(), lambda *args: None)
    mask = np.array(Image.open(tmp_path / 'mask.png'))
    assert report['skin_detail']['enabled']
    assert np.all(mask[:, 52:] == 0)
    if module == 'heal':
        selection = np.array(Image.open(tmp_path / 'selection.png'))
        assert np.all(mask[selection == 0] == 0)
        assert report['masked_pixels'] == 70
    assert report['outside_mask_max_error'] == 0


@pytest.mark.parametrize('options', [
    RunOptions(module='white_teeth', detail_skin=True),
    RunOptions(module='skin_mask', region='body', detail_skin=True),
    RunOptions(module='heal', skin_only=False, detail_skin=True),
])
def test_incompatible_detailed_skin_options_do_not_run_models(tmp_path, options):
    fixture(tmp_path)
    with pytest.raises(ValueError, match='Детальная маска лица'):
        run_pipeline(tmp_path, options, SimpleNamespace(), Event(), lambda *args: None)
    assert not (tmp_path / 'result.png').exists()


def test_face_parser_is_shared_between_teeth_and_skin_and_closed_once(tmp_path, monkeypatch):
    directory = tmp_path / 'face_parser'
    directory.mkdir()
    (directory / 'model-card.json').write_text('{}')
    created, closed = [], []
    def factory(*args):
        model = SimpleNamespace(close=lambda: closed.append(True))
        created.append(model)
        return model
    monkeypatch.setattr('beautystudio.face_parser.FaceParser', factory)
    engines = Engines(tmp_path, 'cpu')
    assert engines.teeth.parser is engines.face_skin.parser and len(created) == 1
    engines.close()
    assert closed == [True]
