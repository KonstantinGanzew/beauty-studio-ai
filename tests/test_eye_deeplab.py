from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip('torch', reason='Optional eye model conversion')
pytestmark = pytest.mark.training


def mat_record(**fields):
    value = np.empty((1, 1), dtype=[(name, object) for name in fields])
    for name, field in fields.items():
        value[name][0, 0] = field
    return value


def parameter(value):
    return mat_record(Value=np.asarray(value, np.float32))


def test_grouped_filter_orders_match_independent_channelwise_sum():
    from training.eye_deeplab import convert_conv_weights
    rng = np.random.default_rng(2026)
    image = rng.normal(size=(1, 4, 5, 6)).astype(np.float32)
    weights = rng.normal(size=(2, 3, 2, 2, 2)).astype(np.float32)
    converted = convert_conv_weights(weights, groups=2)
    legacy = weights.reshape((2, 3, 2, 4), order='F')
    np.testing.assert_array_equal(converted, convert_conv_weights(legacy, groups=2))
    actual = torch.nn.functional.conv2d(torch.from_numpy(image), torch.from_numpy(converted), groups=2).numpy()
    expected = np.zeros((1, 4, 4, 4), np.float32)
    for group in range(2):
        for output in range(2):
            for y in range(4):
                for x in range(4):
                    for channel in range(2):
                        patch = image[0, group * 2 + channel, y:y + 2, x:x + 3]
                        expected[0, group * 2 + output, y, x] += (patch * weights[:, :, channel, output, group]).sum()
    np.testing.assert_allclose(actual, expected, atol=3e-6)


def test_saved_asymmetric_padding_and_dilation_use_native_coordinates():
    from training.eye_deeplab import FrozenEyeLayer
    weights = np.array([1., 2., 3., 4.], np.float32).reshape(2, 2, 1, 1)
    layer = FrozenEyeLayer(dict(Name=np.array(['Conv1']), FilterSize=[[2, 2]], NumChannels=[[1]],
                               NumFilters=[[1]], Stride=[[2, 1]], DilationFactor=[[2, 1]],
                               PaddingMode=np.array(['manual']), PaddingSize=[[1, 0, 0, 1]],
                               Weights=parameter(weights), Bias=parameter([.5])))
    image = np.arange(20, dtype=np.float32).reshape(1, 1, 4, 5)
    padded = np.pad(image[0, 0], ((1, 0), (0, 1)))
    expected = np.array([[.5 + sum(padded[y * 2 + dy * 2, x + dx] * weights[dy, dx, 0, 0]
                                        for dy in range(2) for dx in range(2)) for x in range(5)] for y in range(2)])
    actual = layer(torch.from_numpy(image)).numpy()[0, 0]
    np.testing.assert_allclose(actual, expected)


def test_transposed_filters_and_crop_match_explicit_scatter():
    from training.eye_deeplab import FrozenEyeLayer
    rng = np.random.default_rng(17)
    image = rng.normal(size=(1, 3, 2, 2)).astype(np.float32)
    weights = rng.normal(size=(2, 3, 2, 3)).astype(np.float32)
    bias = np.array([.1, -.2], np.float32)
    layer = FrozenEyeLayer(dict(Name=np.array(['dec_upsample1']), FilterSize=[[2, 3]], NumChannels=[[3]],
                               NumFilters=[[2]], Stride=[[2, 2]], CroppingMode=np.array(['manual']),
                               CroppingSize=[[1, 0, 1, 1]], OutputSizeOffset=[[0, 0]],
                               Weights=parameter(weights), Bias=parameter(bias)))
    expected = np.broadcast_to(bias[None, :, None, None], (1, 2, 4, 5)).copy()
    for channel in range(3):
        for output in range(2):
            for y in range(2):
                for x in range(2):
                    expected[0, output, y * 2:y * 2 + 2, x * 2:x * 2 + 3] += image[0, channel, y, x] * weights[:, :, output, channel]
    np.testing.assert_allclose(layer(torch.from_numpy(image)).numpy(), expected[..., 1:, 1:-1], atol=1e-6)


def test_frozen_batch_norm_uses_saved_population_statistics_and_epsilon():
    from training.eye_deeplab import FrozenEyeLayer
    layer = FrozenEyeLayer(dict(Name=np.array(['bn_Conv1']), Epsilon=[[.001]], NumChannels=[[2]], ChannelDim=[[3]],
                               TrainedMean=np.array([2., -3.]), TrainedVariance=np.array([.1, 4.]),
                               Offset=parameter([1., -2.]), Scale=parameter([.5, 1.5])))
    image = np.arange(8, dtype=np.float32).reshape(1, 2, 2, 2)
    expected = ((image - np.array([2., -3.])[None, :, None, None])
                / np.sqrt(np.array([.1, 4.])[None, :, None, None] + .001)
                * np.array([.5, 1.5])[None, :, None, None] + np.array([1., -2.])[None, :, None, None])
    np.testing.assert_allclose(layer(torch.from_numpy(image)).numpy(), expected, atol=2e-6)
    assert not list(layer.parameters())


def test_reference_crop_rejects_unsupported_odd_offsets():
    from training.eye_deeplab import FrozenEyeLayer
    layer = FrozenEyeLayer(dict(Name=np.array(['dec_crop1']), Location=np.array(['auto']), Mode=np.array(['centercrop'])))
    image = torch.arange(64).reshape(1, 1, 8, 8)
    assert torch.equal(layer(image, torch.zeros(1, 1, 4, 6)), image[..., 2:6, 1:7])
    with pytest.raises(ValueError, match='odd'):
        layer(image, torch.zeros(1, 1, 5, 6))


def toy_layers():
    return [dict(Name=np.array(['input_1']), InputSize=[[256, 256, 3]],
                 Normalization=mat_record(Type=np.array(['zscore']), Mean=np.zeros((1, 1, 3)), Std=np.ones((1, 1, 3)))),
            dict(Name=np.array(['aspp_Relu_1']), Version=[[1.]]),
            dict(Name=np.array(['classification']), Categories=SimpleNamespace(properties={
                'categoryNames': np.array([np.array(['Iris']), np.array(['Background'])], dtype=object).reshape(2, 1),
                'codes': np.array([1, 2])}))]


def test_graph_rejects_duplicate_ports_unknown_endpoints_and_cycles():
    from training.eye_deeplab import FrozenEyeGraph
    # Canonical category cells have one ndarray per entry.
    layers = toy_layers()
    categories = np.empty((2, 1), object)
    categories[0, 0], categories[1, 0] = np.array(['Iris']), np.array(['Background'])
    layers[-1]['Categories'].properties['categoryNames'] = categories
    good = [('input_1', 'aspp_Relu_1'), ('aspp_Relu_1', 'classification')]
    assert FrozenEyeGraph(layers, good).order == [0, 1, 2]
    with pytest.raises(ValueError, match='inputs'):
        FrozenEyeGraph(layers, good + [('input_1', 'aspp_Relu_1')])
    with pytest.raises(ValueError, match='endpoint'):
        FrozenEyeGraph(layers, [('missing', 'aspp_Relu_1')])
    with pytest.raises(ValueError, match='cycle'):
        FrozenEyeGraph(layers, [('classification', 'aspp_Relu_1'), ('aspp_Relu_1', 'classification')])


def test_pinned_input_check_rejects_changed_weights_before_reading_matlab(tmp_path):
    from training.eye_deeplab import load_eye_network
    source = tmp_path / 'unknown.mat'
    source.write_bytes(b'Not a neural model')
    with pytest.raises(ValueError, match='pinned'):
        load_eye_network(source, 'iris')
