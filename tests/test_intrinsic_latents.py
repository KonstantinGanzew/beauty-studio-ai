import numpy as np
import pytest

from training.marigold_stable import MarigoldStable, canonical_noise, latent_shape


def test_latent_shape_tracks_scaled_and_padded_non_square_inputs():
    assert latent_shape(256, 256, 256) == (1, 12, 32, 32)
    assert latent_shape(3909, 6253, 768) == (1, 12, 60, 96)
    assert latent_shape(301, 517, 768) == (1, 12, 56, 96)
    with pytest.raises(ValueError):
        latent_shape(1, 100000, 64)
    with pytest.raises(ValueError):
        latent_shape(256, 256, 127)


def test_canonical_noise_is_representable_in_both_dtypes_without_global_rng_changes():
    torch = pytest.importorskip('torch')
    before = torch.get_rng_state().clone()
    noise = canonical_noise((1, 12, 32, 32), 42)
    assert noise.dtype == torch.float32 and noise.device.type == 'cpu'
    assert torch.equal(noise, noise.half().float())
    assert torch.equal(noise, canonical_noise((1, 12, 32, 32), 42))
    assert not torch.equal(noise, canonical_noise((1, 12, 32, 32), 43))
    assert torch.equal(before, torch.get_rng_state())


def test_explicit_latent_values_match_across_precisions_and_backend_flags_are_restored():
    torch = pytest.importorskip('torch')
    from types import SimpleNamespace

    observed = []

    class Pipeline:
        unet = SimpleNamespace(dtype=torch.float16)

        def __call__(self, image, **kwargs):
            assert 'generator' not in kwargs
            assert torch.is_tensor(image) and image.shape == (1, 3, 256, 256)
            assert not torch.backends.cuda.matmul.allow_tf32
            assert not torch.backends.cudnn.allow_tf32
            observed.append(kwargs['latents'].float())
            return SimpleNamespace(prediction=np.zeros((3, 256, 256, 3), np.float32))

    model = object.__new__(MarigoldStable)
    model.device = 'cpu'
    model.pipeline = Pipeline()
    flags = (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32)
    model._forward(np.zeros((256, 256, 3), np.float32), 256, 4, 42)
    first_noise = model.last_noise.copy()
    model.pipeline.unet.dtype = torch.float32
    model._forward(np.zeros((256, 256, 3), np.float32), 256, 4, 42)
    assert first_noise == model.last_noise and torch.equal(observed[0], observed[1])
    assert flags == (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32)


def test_backend_flags_restored_after_forward_error():
    torch = pytest.importorskip('torch')
    from types import SimpleNamespace

    class BrokenPipeline:
        unet = SimpleNamespace(dtype=torch.float32)

        def __call__(self, *args, **kwargs):
            raise RuntimeError('controlled unit test failure')

    model = object.__new__(MarigoldStable)
    model.device = 'cpu'
    model.pipeline = BrokenPipeline()
    flags = (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32)
    with pytest.raises(RuntimeError):
        model._forward(np.zeros((64, 64, 3), np.float32), 64, 1, 42)
    assert flags == (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32)


def test_published_preprocessor_matches_hwc_and_bchw_without_weights():
    torch = pytest.importorskip('torch')
    from beautystudio.model_store import ROOT
    from training.marigold_reference import optional_environment

    if not (ROOT / '.runtime/marigold-audit').is_dir():
        pytest.skip('Optional Marigold research wheels are not installed.')
    optional_environment()
    from diffusers.pipelines.marigold.marigold_image_processing import MarigoldImageProcessor

    processor = MarigoldImageProcessor(vae_scale_factor=8)
    for height, width, resolution in ((71, 103, 128), (256, 256, 256), (85, 193, 128)):
        pixels = (np.arange(height * width * 3, dtype=np.uint32) % 65536).astype(np.float32).reshape(height, width, 3) / 65535
        tensor = torch.from_numpy(pixels).permute(2, 0, 1).unsqueeze(0).contiguous()
        old_image, old_padding, old_original = processor.preprocess(pixels, resolution, dtype=torch.float32)
        new_image, new_padding, new_original = processor.preprocess(tensor, resolution, dtype=torch.float32)
        assert torch.equal(old_image, new_image)
        assert old_padding == new_padding and old_original == new_original
        assert latent_shape(height, width, resolution)[2:] == tuple(size // 8 for size in new_image.shape[2:])
