from types import SimpleNamespace

import numpy as np
import pytest

from beautystudio.frequency import FrequencyModel, reconstruct, split_residual, structure_base


@pytest.mark.parametrize('dtype', [np.uint8, np.uint16])
def test_full_integer_range_reconstructs_without_bias_overflow_or_clipping(dtype):
    maximum = np.iinfo(dtype).max
    plane = (np.arange(65536, dtype=np.uint32) % (maximum+1)).reshape(256, 256).astype(dtype)
    source = np.stack([plane, np.roll(plane, 23, 0), np.roll(plane, 81, 1)], axis=2)
    base = (maximum-source).astype(dtype)
    positive, negative = split_residual(source, base)
    np.testing.assert_array_equal(reconstruct(base, positive, negative), source)
    assert not np.any((positive > 0) & (negative > 0))
    assert np.all(base.astype(np.int32) + positive <= maximum)


def test_residual_reconstruction_rejects_mismatched_depth_and_saturating_layers():
    base = np.full((2, 3, 3), 250, np.uint8)
    empty = np.zeros_like(base)
    with pytest.raises(ValueError, match='clip'):
        reconstruct(base, np.full_like(base, 6), empty)
    with pytest.raises(ValueError, match='clip'):
        reconstruct(base, empty, np.full_like(base, 251))
    with pytest.raises(ValueError, match='depth'):
        split_residual(base, base.astype(np.uint16))


def test_native_tiling_preserves_masks_and_integer_precision_across_overlap():
    source = np.full((513, 641, 3), 54321, np.uint16)
    mask = np.zeros(source.shape[:2], np.uint8)
    mask[45:470, 21:595] = 128
    calls = []
    def prediction(image, level):
        calls.append((image.shape, level))
        return image.astype(np.float32)/65535 * .5, np.zeros((512, 512), np.float32)
    model = SimpleNamespace(predict_tile=prediction, fallback=None,
                            session=SimpleNamespace(get_providers=lambda: ['test']))
    base, report = structure_base(model, source, mask, .6)
    np.testing.assert_array_equal(base[mask == 0], source[mask == 0])
    expected = round(54321*(1-128/255) + 54321*.5*128/255)
    assert np.all(base[mask > 0] == expected)
    assert report['tiles'] > 1 and all(shape == (512, 512, 3) for shape, _ in calls)
    np.testing.assert_array_equal(reconstruct(base, *split_residual(source, base)), source)


def test_empty_support_runs_no_network_and_cancellation_stops_before_next_tile():
    source = np.zeros((513, 641, 3), np.uint8)
    model = SimpleNamespace(predict_tile=lambda *_: pytest.fail('Must not run'), fallback=None,
                            session=SimpleNamespace(get_providers=lambda: ['test']))
    output, report = structure_base(model, source, np.zeros(source.shape[:2], np.uint8))
    np.testing.assert_array_equal(output, source)
    assert report['tiles'] == 0
    def cancel():
        raise RuntimeError('cancelled')
    with pytest.raises(RuntimeError, match='cancelled'):
        structure_base(model, source, np.full(source.shape[:2], 255, np.uint8), checkpoint=cancel)


def test_frequency_model_rejects_bad_level_and_invalid_neural_output():
    model = object.__new__(FrequencyModel)
    base = np.zeros((1, 3, 512, 512), np.float32)
    edges = np.zeros((1, 1, 512, 512), np.float32)
    model.session = SimpleNamespace(run=lambda *_: [base, edges])
    source = np.zeros((512, 512, 3), np.uint16)
    for level in (.1, 1.1, np.nan):
        with pytest.raises(ValueError):
            model.predict_tile(source, level)
    base[0, 0, 0, 0] = np.inf
    with pytest.raises(ValueError, match='Invalid'):
        model.predict_tile(source)


def test_frequency_gpu_failure_retries_cpu_once_without_swallowing_cpu_error():
    model = object.__new__(FrequencyModel)
    def failed(*args):
        raise RuntimeError('simulated GPU failure')
    model.session = SimpleNamespace(run=failed, get_providers=lambda: ['DmlExecutionProvider'])
    base = np.full((1, 3, 512, 512), .25, np.float32)
    edges = np.full((1, 1, 512, 512), .5, np.float32)
    calls = []
    def create(gpu):
        calls.append(gpu)
        return SimpleNamespace(run=lambda *_: [base, edges], get_providers=lambda: ['CPUExecutionProvider'])
    model.create_session = create
    actual, _ = model.predict_tile(np.zeros((512, 512, 3), np.uint8))
    np.testing.assert_array_equal(actual, base[0].transpose(1, 2, 0))
    assert calls == [False]
    model.session.run = failed
    with pytest.raises(RuntimeError):
        model.predict_tile(np.zeros((512, 512, 3), np.uint8))


def test_document_bridge_rejects_changed_source_base_and_metadata(tmp_path):
    import json
    from beautystudio.imaging import save_rgb
    from beautystudio.model_store import digest
    from scripts.frequency_document import verify_review

    source, base = tmp_path / 'input.png', tmp_path / 'base.png'
    pixels = np.full((16, 20, 3), 12345, np.uint16)
    save_rgb(source, pixels)
    save_rgb(base, pixels)
    report = {'protocol': 'neural-frequency-review-v1', 'source_sha256': digest(source),
              'files_sha256': {'base.png': digest(base)}, 'shape': list(pixels.shape),
              'dtype': 'uint16', 'reconstruction_max_error': 0, 'outside_support_error': 0}
    def write_report():
        (tmp_path / 'report.json').write_text(json.dumps(report), encoding='utf-8')
    write_report()
    assert verify_review(source, tmp_path)['dtype'] == 'uint16'
    save_rgb(base, pixels + 1)
    with pytest.raises(ValueError, match='match'):
        verify_review(source, tmp_path)
    save_rgb(base, pixels)
    save_rgb(source, pixels + 1)
    with pytest.raises(ValueError, match='match'):
        verify_review(source, tmp_path)
    save_rgb(source, pixels)
    report['shape'] = [20, 16, 3]
    write_report()
    with pytest.raises(ValueError, match='geometry'):
        verify_review(source, tmp_path)
