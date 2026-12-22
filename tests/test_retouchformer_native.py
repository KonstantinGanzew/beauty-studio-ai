from types import SimpleNamespace

import numpy as np
import pytest

from training import retouchformer_native as native


@pytest.mark.training
def test_native_adapter_keeps_rgb16_low_bits_without_rgb8_conversion(monkeypatch, tmp_path):
    torch = pytest.importorskip('torch')

    class Echo(torch.nn.Module):
        def forward(self, tensor):
            return tensor, None

    monkeypatch.setattr(native, 'RetouchFormerReference', lambda *_: SimpleNamespace(device='cpu', model=Echo()))
    model = native.RetouchFormerNative(tmp_path, 'cpu')
    image = np.random.default_rng(42).integers(0, 65536, (512, 512, 3), dtype=np.uint16)
    result = np.rint(model.predict_tile(image)*65535).astype(np.uint16)
    np.testing.assert_array_equal(result, image)


@pytest.mark.training
def test_cuda_initialization_runtime_error_falls_back_to_cpu(monkeypatch, tmp_path):
    torch = pytest.importorskip('torch')
    calls = []

    def reference(directory, device):
        calls.append(device)
        if device == 'cuda':
            raise RuntimeError('Injected CUDA initialization failure')
        return SimpleNamespace(device='cpu', model=None)

    monkeypatch.setattr(native, 'RetouchFormerReference', reference)
    monkeypatch.setattr(torch.cuda, 'empty_cache', lambda: None)
    model = native.RetouchFormerNative(tmp_path, 'cuda')
    assert calls == ['cuda', 'cpu'] and model.device == 'cpu' and model.fallback


@pytest.mark.training
def test_invalid_reference_assets_are_not_hidden_by_fallback(monkeypatch, tmp_path):
    pytest.importorskip('torch')
    calls = []

    def reference(directory, device):
        calls.append(device)
        raise ValueError('Pinned reference asset changed')

    monkeypatch.setattr(native, 'RetouchFormerReference', reference)
    with pytest.raises(ValueError, match='Pinned reference'):
        native.RetouchFormerNative(tmp_path, 'cuda')
    assert calls == ['cuda']
