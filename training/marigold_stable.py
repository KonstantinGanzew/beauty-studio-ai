"""Marigold research adapter with explicit, device-independent initial latent values."""
import hashlib

from .marigold_reference import MarigoldReference

NOISE_POLICY = 'cpu-float32-normal-rounded-to-fp16-v1'


def latent_shape(height, width, resolution):
    if min(height, width) < 1 or resolution < 8 or resolution % 8:
        raise ValueError('Positive image size and analysis resolution divisible by eight required.')
    maximum = max(height, width)
    h, w = height * resolution // maximum, width * resolution // maximum
    if not h or not w:
        raise ValueError('Extreme input aspect ratio.')
    return 1, 12, (h + 7) // 8, (w + 7) // 8


def canonical_noise(shape, seed):
    import torch

    if len(shape) != 4 or shape[:2] != (1, 12) or min(shape) <= 0 or not 0 <= seed < 2 ** 32:
        raise ValueError('Invalid intrinsic latent shape or seed.')
    generator = torch.Generator(device='cpu').manual_seed(seed)
    # Quantize once, on CPU, so every value is exactly representable in both compute dtypes.
    return torch.randn(shape, generator=generator, dtype=torch.float32, device='cpu').half().float()


class MarigoldStable(MarigoldReference):
    def __init__(self, directory, device='auto', precision='auto'):
        if precision not in ('auto', 'float32'):
            raise ValueError('Select auto or float32 computation.')
        self.precision = precision
        self.last_noise = None
        super().__init__(directory, device)

    def _load(self, device):
        import torch
        from diffusers import MarigoldIntrinsicsPipeline

        dtype = torch.float16 if device == 'cuda' and self.precision == 'auto' else torch.float32
        self.pipeline = MarigoldIntrinsicsPipeline.from_pretrained(
            str(self.directory), local_files_only=True, use_safetensors=True,
            variant='fp16', torch_dtype=dtype)
        self.pipeline.to(device)
        self.pipeline.set_progress_bar_config(disable=True)
        if (self.pipeline.target_properties['target_names'] != ['albedo', 'shading', 'residual']
                or self.pipeline.vae_scale_factor != 8 or self.pipeline.unet.config.out_channels != 12):
            raise ValueError('Unexpected pinned intrinsic latent contract.')
        self.device = device

    def _forward(self, image, resolution, steps, seed):
        import torch

        noise = canonical_noise(latent_shape(*image.shape[:2], resolution), seed)
        self.last_noise = {'policy': NOISE_POLICY, 'seed': seed, 'shape': list(noise.shape),
                           'float32_sha256': hashlib.sha256(noise.numpy().tobytes()).hexdigest()}
        latents = noise.to(device=self.device, dtype=self.pipeline.unet.dtype)
        # Diffusers 0.35.1 latent validation reads the last two dimensions as H/W.
        # An explicit BCHW tensor avoids its inconsistent validation of HWC NumPy input.
        tensor = torch.from_numpy(image).permute(2, 0, 1).unsqueeze(0).contiguous()
        old_matmul = torch.backends.cuda.matmul.allow_tf32
        old_cudnn = torch.backends.cudnn.allow_tf32
        try:
            # The float32 diagnostic excludes TF32; restore the process-wide settings afterwards.
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
            with torch.inference_mode():
                return self.pipeline(tensor, num_inference_steps=steps, ensemble_size=1,
                                     processing_resolution=resolution, match_input_resolution=True,
                                     batch_size=1, latents=latents, output_type='np').prediction
        finally:
            torch.backends.cuda.matmul.allow_tf32 = old_matmul
            torch.backends.cudnn.allow_tf32 = old_cudnn
