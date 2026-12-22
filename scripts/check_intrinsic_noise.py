"""Document dtype-dependent initial diffusion noise; no claim about full-model parity."""
import json

from beautystudio.model_store import ROOT


def check():
    import torch

    shape = (1, 12, 32, 32)
    state = torch.get_rng_state().clone()
    half = torch.randn(shape, dtype=torch.float16, generator=torch.Generator().manual_seed(42)).float()
    single = torch.randn(shape, dtype=torch.float32, generator=torch.Generator().manual_seed(42))
    delta = (half - single).abs()
    report = {'shape': shape, 'seed': 42, 'torch': torch.__version__,
              'same_seed_dtype_noise_max_abs_error': float(delta.max()),
              'same_seed_dtype_noise_mean_abs_error': float(delta.mean()),
              'float32_to_float16_rounding_max_abs_error': float((single - single.half().float()).abs().max()),
              'global_cpu_rng_unchanged': bool(torch.equal(state, torch.get_rng_state())),
              'full_model_shared_latents_parity_tested': False}
    path = ROOT / '.artifacts/marigold-noise-v1.json'
    with path.open('x', encoding='utf-8') as stream:
        json.dump(report, stream, indent=2)
    print(json.dumps(report))


if __name__ == '__main__':
    check()
