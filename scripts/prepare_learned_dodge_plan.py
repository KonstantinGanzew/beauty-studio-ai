"""Freeze native rendering and CPU/precision comparisons before training outcomes are known."""
import json

from beautystudio.model_store import ROOT, digest


def prepare():
    if (ROOT/'runs/intrinsic-field-learning-v1/report.json').exists():
        raise ValueError('This preview plan must be frozen before training outcomes exist.')
    sources = [('.artifacts/photometric-highres/validation/source.png', 8,
                '3ef9c6d88c1dd085b97f4f13cbca0cd81901e1a0502d568eb3d155c52dd3e29d'),
               ('.artifacts/rgb16-highres/input.png', 16,
                'c42450e412924ce9f76e9d423ec15a11f5810b2d1eea76ea39404e815f31bee1')]
    cases = []
    for source, depth, checksum in sources:
        if digest(ROOT/source) != checksum:
            raise ValueError('Frozen native engineering source changed.')
        for variant in ('rgb-control', 'rgb-intrinsic'):
            name = 'learned-dodge-'+variant.removeprefix('rgb-')+str(depth)+'-v1'
            cases.append({'id': name, 'input': source, 'input_sha256': checksum,
                          'depth': depth, 'variant': variant, 'device': 'auto', 'precision': 'auto', 'strength': .5})
    for device, precision, suffix in (('cpu', 'auto', 'cpu'), ('cuda', 'float32', 'cuda-float32')):
        cases.append({'id': 'learned-dodge-intrinsic8-'+suffix+'-v1', 'input': sources[0][0],
                      'input_sha256': sources[0][2], 'depth': 8, 'variant': 'rgb-intrinsic',
                      'device': device, 'precision': precision, 'strength': .5})
    code = ['scripts/review_learned_dodge.py', 'scripts/run_learned_dodge_previews.py',
            'scripts/verify_learned_dodge.py', 'training/intrinsic_field_candidate.py',
            'training/intrinsic_features.py', 'training/intrinsic_field_net.py',
            'training/marigold_stable.py', 'training/marigold_reference.py',
            'beautystudio/photometric.py', 'beautystudio/imaging.py', 'beautystudio/faces.py', 'beautystudio/engines.py']
    plan = {'protocol': 'learned-dodge-native-study-v1',
            'training_plan_sha256': digest(ROOT/'data/examples/intrinsic-field-plan-v1.json'),
            'cases': cases, 'code_sha256': {path: digest(ROOT/path) for path in code},
            'base_model_manifest_sha256': digest(ROOT/'models/manifest.json'),
            'fixed_before_training_outcomes': True, 'underlying_photographs': 1,
            'rgb16_source': 'Existing engineering conversion; not native RAW.',
            'source_is_preservation_control_not_expert_target': True,
            'checks': ['native dtype and ICC', 'source bytes unchanged', 'zero changes outside/protected',
                       'saved neural features and field reconstruction', 'strength 0 and 1',
                       'CPU and CUDA float16/float32 full-pipeline differences, reported without equivalence assumption'],
            'quality_gate': 'No professional target is available; native preview cannot establish retouch quality.',
            'production_enabled': False}
    output = ROOT/'data/examples/learned-dodge-native-plan-v1.json'
    with output.open('x', encoding='utf-8') as stream:
        json.dump(plan, stream, indent=2)
    print(json.dumps({'plan_sha256': digest(output), 'cases': len(cases), 'underlying_photographs': 1}))


if __name__ == '__main__':
    prepare()
