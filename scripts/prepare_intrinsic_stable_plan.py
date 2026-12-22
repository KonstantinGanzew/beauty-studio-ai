"""Freeze a precision experiment and three-seed decomposition checks before inference."""
import json

from beautystudio.model_store import ROOT, digest
from training.marigold_stable import NOISE_POLICY


def prepare():
    previous_path = ROOT / 'data/examples/intrinsic-controls-plan-v1.json'
    previous = json.loads(previous_path.read_text(encoding='utf-8'))
    cpu_input = ROOT / '.artifacts/marigold-cpu-v1/input.png'
    previous_cpu = json.loads((cpu_input.parent / 'report.json').read_text(encoding='utf-8'))
    if digest(cpu_input) != previous_cpu['input_sha256']:
        raise ValueError('Previous CPU fixture changed.')
    plan = {'protocol': 'marigold-stable-latents-v1', 'noise_policy': NOISE_POLICY,
            'previous_plan_sha256': digest(previous_path), 'samples': previous['samples'],
            'catalog_sha256': previous['catalog_sha256'],
            'numerical': {'input': cpu_input.relative_to(ROOT).as_posix(), 'sha256': digest(cpu_input),
                          'resolution': 256, 'steps': 4, 'seed': 42,
                          'modes': ['cuda-half', 'cuda-half-repeat', 'forced-cpu', 'cpu-repeat', 'cuda-float32', 'fresh-cpu'],
                          'requirements': ['identical initial latent values', 'exact repeat on each tested device',
                                           'fallback equals separate CPU initialization', 'report all cross-device errors'],
                          'cross_device_retouched_image_equivalence_claim': False},
            'controls': {'resolution': 768, 'steps': 4, 'seeds': [42, 43, 44],
                         'compute_precision': 'auto', 'methods': ['each-seed', 'pointwise-median-three-seeds'],
                         'diagnostic_gates': previous['diagnostic_gates'],
                         'selection': 'Report all three seeds and their median; do not choose the best seed after inference.'},
            'scope': 'Shared latent values isolate dtype arithmetic; multiple seeds assess decomposition sensitivity on the same limited controls.',
            'production_enabled': False, 'training_allowed': False,
            'reserved_test_inference_allowed': False, 'professional_quality_claim_allowed': False}
    destination = ROOT / 'data/examples/intrinsic-stable-plan-v1.json'
    with destination.open('x', encoding='utf-8') as stream:
        json.dump(plan, stream, indent=2)
    print(json.dumps({'plan_sha256': digest(destination), 'control_seeds': plan['controls']['seeds']}))


if __name__ == '__main__':
    prepare()
