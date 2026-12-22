"""Check real eye-model execution on CPU/DirectML and recovery from GPU failure."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort

from training.eye_candidate import EyeCandidate
from training.periorbital import PeriorbitalCandidate
from training.vessel_candidate import VesselCandidate


def verify(directory, output, model_type='nousias'):
    if output.exists():
        raise ValueError('Use a new verification directory.')
    if model_type not in ('nousias', 'periorbital', 'partial-vessel'):
        raise ValueError('Unknown eye model type.')
    factory = {'periorbital': PeriorbitalCandidate, 'nousias': EyeCandidate, 'partial-vessel': VesselCandidate}[model_type]
    cpu, automatic = factory(directory, 'cpu'), factory(directory, 'auto')
    output.mkdir(parents=True)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    options.enable_mem_pattern = False
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.enable_profiling = True
    options.profile_file_prefix = str(output / 'execution')
    profile_session = ort.InferenceSession(str(cpu.path), options, providers=automatic.session.get_providers())
    checks = []
    for seed in (19, 2026):
        limits = (0, 255) if model_type == 'nousias' else (-1, 1)
        image = np.random.default_rng(seed).uniform(*limits, (1, 3, 256, 256)).astype(np.float32)
        expected, actual = cpu.predict_tensor(image), automatic.predict_tensor(image)
        profiled = profile_session.run(['probabilities'], {'image': image})[0]
        difference = float(np.abs(expected - actual).max())
        if difference > 1e-4 or not np.isfinite(profiled).all() or np.abs(actual - profiled).max() > 1e-4:
            raise ValueError('Eye CPU/DirectML equivalence failed.')
        checks.append({'seed': seed, 'max_absolute_difference': difference})
    events = json.loads(Path(profile_session.end_profiling()).read_text(encoding='utf-8'))
    providers = Counter(event.get('args', {}).get('provider') for event in events
                        if event.get('cat') == 'Node' and event.get('args', {}).get('provider'))
    fallback = 'not applicable: DirectML unavailable or initialization failed'
    if 'DmlExecutionProvider' in automatic.session.get_providers():
        class FailedSession:
            def get_providers(self):
                return ['DmlExecutionProvider', 'CPUExecutionProvider']

            def run(self, *args, **kwargs):
                raise RuntimeError('simulated GPU execution failure')

        automatic.session = FailedSession()
        recovered = automatic.predict_tensor(image)
        if not np.array_equal(recovered, expected) or automatic.session.get_providers() != ['CPUExecutionProvider']:
            raise ValueError('Eye fallback did not recover exact CPU output.')
        fallback = 'passed: simulated GPU execution failure recovered exact CPU output'
    report = {'kind': cpu.kind, 'model_sha256': cpu.card['sha256'], 'equivalence': checks,
              'profile_node_events_by_provider': dict(providers), 'fallback': fallback,
              'input': 'Two seeded synthetic RGB tensors; not a segmentation-quality assessment.',
              'production_enabled': False}
    if model_type == 'nousias':
        report['matlab_runtime_equivalence_verified'] = False
    (output / 'report.json').write_text(json.dumps(report, indent=2, allow_nan=False), encoding='utf-8')
    print(json.dumps(report))
    cpu.close()
    automatic.close()
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-dir', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--model-type', choices=['nousias', 'periorbital', 'partial-vessel'], default='nousias')
    args = parser.parse_args()
    verify(args.model_dir, args.output, args.model_type)
