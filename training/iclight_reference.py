"""Local IC-Light research; adapted from lllyasviel/IC-Light (Apache-2.0).

Reference: bcf3f29ca85be8a4686215f477b546f5030be8b7/gradio_demo.py.
Changes: pinned offline assets, bounded RGB8 input, caller-supplied foreground,
streamed offset merge, no Gradio/BRIA/downloads, optional same-size second pass.
This generates new pixels and is NOT an identity-preserving retouching module.
"""
import gc
import json
from pathlib import Path

import numpy as np

from beautystudio.model_store import digest
from scripts.download_iclight_research import CATALOG, CATALOG_SHA
from training.marigold_reference import optional_environment


def validate_assets(directory):
    directory = Path(directory).resolve()
    if digest(CATALOG) != CATALOG_SHA:
        raise ValueError("Pinned IC-Light asset catalog changed.")
    catalog = json.loads(CATALOG.read_text(encoding="utf-8"))
    for row in catalog["assets"]:
        path = (directory / row["path"]).resolve()
        if (not path.is_relative_to(directory) or not path.is_file()
                or path.stat().st_size != row["bytes"] or digest(path) != row["sha256"]):
            raise ValueError("Missing or changed IC-Light asset: " + row["path"])
    return directory


def foreground_on_gray(rgb, alpha):
    if (rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3
            or alpha.shape != rgb.shape[:2] or not np.isfinite(alpha).all()
            or alpha.min() < 0 or alpha.max() > 1):
        raise ValueError("Expected RGB8 pixels and a finite 0..1 foreground mask.")
    return np.clip(127 + (rgb.astype(np.float32) - 127) * alpha[..., None],
                   0, 255).astype(np.uint8)


def append_condition(sample, condition):
    import torch

    if (sample.ndim != 4 or condition.ndim != 4 or sample.shape[1] != 4
            or condition.shape[1] != 4 or sample.shape[2:] != condition.shape[2:]
            or condition.shape[0] == 0 or sample.shape[0] % condition.shape[0]):
        raise ValueError("Invalid IC-Light foreground latent batch.")
    condition = condition.to(sample).repeat(sample.shape[0] // condition.shape[0], 1, 1, 1)
    return torch.cat((sample, condition), dim=1)


class ICLightReference:
    def __init__(self, directory, device="cuda"):
        if device not in ("cpu", "cuda"):
            raise ValueError("Select cpu or cuda explicitly for this research adapter.")
        self.directory = validate_assets(directory)
        optional_environment()
        import torch
        from diffusers import (AutoencoderKL, DPMSolverMultistepScheduler,
                               StableDiffusionImg2ImgPipeline, StableDiffusionPipeline,
                               UNet2DConditionModel)
        from diffusers.models.attention_processor import AttnProcessor2_0
        from safetensors import safe_open
        from transformers import CLIPTextModel, CLIPTokenizer

        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable; select cpu for a separately measured run.")
        self.device = device
        base = str(self.directory / "base")
        options = {"local_files_only": True, "use_safetensors": True}
        print(json.dumps({"stage": "load-unet"}), flush=True)
        unet = UNet2DConditionModel.from_pretrained(base, subfolder="unet", **options)
        with torch.no_grad():
            old = unet.conv_in
            new = torch.nn.Conv2d(8, old.out_channels, old.kernel_size,
                                  old.stride, old.padding)
            new.weight.zero_()
            new.weight[:, :4].copy_(old.weight)
            new.bias.copy_(old.bias)
            unet.conv_in = new
            del old, new
            # Merge in FP32, as upstream, without constructing another full UNet.
            state = unet.state_dict()
            with safe_open(str(self.directory / "iclight_sd15_fc.safetensors"),
                           framework="pt", device="cpu") as offsets:
                if set(offsets.keys()) != set(state):
                    raise ValueError("IC-Light offset keys differ from the base architecture.")
                for name, value in state.items():
                    offset = offsets.get_tensor(name)
                    if offset.shape != value.shape:
                        raise ValueError("IC-Light offset shape mismatch: " + name)
                    value.add_(offset)
                del offset
            del state
        forward = unet.forward

        def conditioned_forward(sample, timestep, encoder_hidden_states, **kwargs):
            cross = kwargs.pop("cross_attention_kwargs", None)
            if not isinstance(cross, dict) or set(cross) != {"concat_conds"}:
                raise ValueError("IC-Light requires one foreground latent condition.")
            return forward(append_condition(sample, cross["concat_conds"]), timestep,
                           encoder_hidden_states, cross_attention_kwargs={}, **kwargs)

        unet.forward = conditioned_forward
        dtype = torch.float16 if device == "cuda" else torch.float32
        unet.to(device=device, dtype=dtype)
        unet.set_attn_processor(AttnProcessor2_0())
        print(json.dumps({"stage": "load-text-and-vae"}), flush=True)
        self.tokenizer = CLIPTokenizer.from_pretrained(base, subfolder="tokenizer", local_files_only=True)
        self.text = CLIPTextModel.from_pretrained(base, subfolder="text_encoder", **options).to(device, dtype)
        self.vae = AutoencoderKL.from_pretrained(base, subfolder="vae", **options).to(
            device, torch.bfloat16 if device == "cuda" else torch.float32)
        self.vae.set_attn_processor(AttnProcessor2_0())
        scheduler_options = dict(num_train_timesteps=1000, beta_start=0.00085, beta_end=0.012,
                                 algorithm_type="sde-dpmsolver++", use_karras_sigmas=True, steps_offset=1)
        components = dict(vae=self.vae, text_encoder=self.text, tokenizer=self.tokenizer, unet=unet,
                          safety_checker=None, requires_safety_checker=False, feature_extractor=None,
                          image_encoder=None)
        self.t2i = StableDiffusionPipeline(scheduler=DPMSolverMultistepScheduler(**scheduler_options), **components)
        self.i2i = StableDiffusionImg2ImgPipeline(scheduler=DPMSolverMultistepScheduler(**scheduler_options), **components)
        self.t2i.set_progress_bar_config(disable=True)
        self.i2i.set_progress_bar_config(disable=True)
        for component in (self.text, self.vae, unet):
            component.eval()
        gc.collect()
        print(json.dumps({"stage": "model-ready", "device": device}), flush=True)

    def _encode_pixels(self, rgb):
        import torch

        pixels = torch.from_numpy(np.ascontiguousarray(rgb.transpose(2, 0, 1)[None])).float() / 127 - 1
        return self.vae.encode(pixels.to(self.vae.device, self.vae.dtype)).latent_dist.mode() * self.vae.config.scaling_factor

    def _decode(self, latents):
        sample = self.vae.decode(latents.to(self.vae.dtype) / self.vae.config.scaling_factor).sample
        rgb = sample[0].movedim(0, -1).detach().float().cpu().numpy()
        if not np.isfinite(rgb).all():
            raise ValueError("Non-finite IC-Light pixels.")
        return np.clip(rgb * 127.5 + 127.5, 0, 255).astype(np.uint8)

    def _prompt(self, text):
        import torch

        # Bound this experiment to one full CLIP chunk; never silently truncate.
        ids = self.tokenizer(text, add_special_tokens=True)["input_ids"]
        length = self.tokenizer.model_max_length
        if len(ids) > length:
            raise ValueError("Research prompts must fit one CLIP chunk.")
        ids += [self.tokenizer.eos_token_id] * (length - len(ids))
        return self.text(torch.tensor([ids], device=self.device, dtype=torch.int64)).last_hidden_state

    def predict(self, foreground, *, prompt="portrait photograph, soft studio lighting, best quality",
                negative="lowres, bad anatomy, bad hands, cropped, worst quality",
                steps=25, seed=12345, cfg=2.0, second_pass=True):
        import torch

        if (foreground.dtype != np.uint8 or foreground.ndim != 3 or foreground.shape[2] != 3
                or any(side < 256 or side > 768 or side % 64 for side in foreground.shape[:2])
                or not 1 <= steps <= 50 or not 1 <= cfg <= 10 or not 0 <= seed < 2**32):
            raise ValueError("Research bounds: RGB8, 256..768 sides divisible by 64, 1..50 steps.")
        with torch.inference_mode():
            condition = self._encode_pixels(foreground)
            reconstruction = self._decode(condition)
            positive, negative_embeds = self._prompt(prompt), self._prompt(negative)
            rng = torch.Generator(device=self.device).manual_seed(seed)
            arguments = dict(prompt_embeds=positive, negative_prompt_embeds=negative_embeds,
                             generator=rng, output_type="latent", guidance_scale=cfg,
                             cross_attention_kwargs={"concat_conds": condition})
            def progress(_pipe, index, _timestep, values):
                if index % 5 == 0:
                    print(json.dumps({"denoising_step": index}), flush=True)
                return values
            arguments["callback_on_step_end"] = progress
            latent = self.t2i(width=foreground.shape[1], height=foreground.shape[0],
                              num_inference_steps=steps, **arguments).images
            first = self._decode(latent)
            final = first
            if second_pass:
                latent = self._encode_pixels(first).to(self.device, self.t2i.unet.dtype)
                latent = self.i2i(image=latent, strength=0.5,
                                  num_inference_steps=2 * steps, **arguments).images
                final = self._decode(latent)
        return {"vae_reconstruction": reconstruction, "first_pass": first, "second_pass": final}

    def close(self):
        self.t2i = self.i2i = self.vae = self.text = self.tokenizer = None
        gc.collect()
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
