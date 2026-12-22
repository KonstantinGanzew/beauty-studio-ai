"""Record repeated real inference, model-state and RNG fingerprints before any gate."""
import argparse
import hashlib
import json
from pathlib import Path
import socket
import sys
import time

import numpy as np

from beautystudio.imaging import load_rgb, sample_max
from beautystudio.model_store import ROOT, digest
from training.retouchformer_reference import CATALOG


def state_digest(module):
    import torch
    result = hashlib.sha256()
    for name, value in sorted(module.state_dict().items()):
        result.update(name.encode('utf-8'))
        result.update(str((str(value.dtype), tuple(value.shape))).encode('ascii'))
        result.update(value.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
    return result.hexdigest()


def audit(args):
    import torch
    from training.retouchformer_native import RetouchFormerNative

    if args.output.exists() or not 2 <= args.repeats <= 8:
        raise ValueError('Use a new output directory and 2..8 repeats.')
    source, _ = load_rgb(args.input)
    left, top = args.crop
    if not (0 <= left <= source.shape[1]-512 and 0 <= top <= source.shape[0]-512):
        raise ValueError('Native audit crop must fit the input.')
    tile = source[top:top+512, left:left+512].copy()
    del source
    args.output.mkdir(parents=True)
    torch.manual_seed(42)
    torch.set_num_threads(2)
    attempts, connection = [], socket.socket.connect

    def deny_network(instance, address):
        attempts.append(str(address[0]))
        raise RuntimeError('Network disabled for the repeat audit.')

    class Tracked(torch.nn.Module):
        def __init__(self, original):
            super().__init__()
            self.original = original
            self.calls = []

        def forward(self, tensor):
            self.calls.append(tensor.device.type)
            if args.force_fallback and tensor.device.type == 'cuda':
                raise RuntimeError('Deliberate CUDA failure, no actual out-of-memory.')
            return self.original(tensor)

    model, rows, arrays = None, [], []
    socket.socket.connect = deny_network
    try:
        model = RetouchFormerNative(args.model_dir, args.device)
        if args.force_fallback and model.device != 'cuda':
            raise ValueError('Forced fallback requires an initially available CUDA model.')
        tracked = Tracked(model.reference.model)
        tracked.eval()
        model.reference.model = tracked
        initial_state = state_digest(tracked.original)
        initial_rng = hashlib.sha256(torch.get_rng_state().numpy().tobytes()).hexdigest()
        for index in range(args.repeats):
            started = time.perf_counter()
            output = model.predict_tile(tile)
            elapsed = time.perf_counter()-started
            path = args.output / f'prediction-{index+1}.npy'
            np.save(path, output, allow_pickle=False)
            arrays.append(output)
            difference = np.abs(output-arrays[0])
            first = np.rint(np.clip(arrays[0], 0, 1)*sample_max(tile)).astype(np.int32)
            rounded = np.rint(np.clip(output, 0, 1)*sample_max(tile)).astype(np.int32)
            record = {'index': index+1, 'device': model.device, 'seconds': elapsed,
                      'output_sha256': digest(path), 'output_file': path.name,
                      'raw_max_difference_from_first': float(difference.max()),
                      'raw_mean_difference_from_first': float(difference.astype(np.float64).mean()),
                      'native_max_difference_from_first': int(np.abs(rounded-first).max()),
                      'native_changed_channels': int(np.count_nonzero(rounded != first)),
                      'state_sha256': state_digest(tracked.original),
                      'cpu_rng_sha256': hashlib.sha256(torch.get_rng_state().numpy().tobytes()).hexdigest(),
                      'modules_in_training_mode': sum(int(module.training) for module in tracked.modules()),
                      'forward_calls_so_far': list(tracked.calls)}
            rows.append(record)
            # Preserve evidence even when a later call fails or is interrupted.
            (args.output / 'partial.json').write_text(json.dumps(rows, indent=2), encoding='utf-8')
            print(json.dumps({key: record[key] for key in ('index', 'device', 'seconds', 'raw_max_difference_from_first', 'native_max_difference_from_first', 'modules_in_training_mode')}), flush=True)
        fallback, calls = model.fallback, list(tracked.calls)
    finally:
        if model:
            model.close()
        socket.socket.connect = connection
    stable = all(row['raw_max_difference_from_first'] == 0 and row['state_sha256'] == initial_state
                 and row['cpu_rng_sha256'] == initial_rng and row['modules_in_training_mode'] == 0 for row in rows)
    report = {'protocol': 'retouchformer-repeat-audit-v1', 'input_sha256': digest(args.input),
              'crop_xy': [left, top], 'dtype': str(tile.dtype), 'shape': list(tile.shape),
              'initial_state_sha256': initial_state, 'initial_cpu_rng_sha256': initial_rng,
              'requested_device': args.device, 'force_fallback': args.force_fallback,
              'fallback': fallback, 'forward_calls': calls, 'rows': rows, 'strict_repeat_passed': stable,
              'network_attempts': attempts, 'catalog_sha256': digest(CATALOG),
              'source_hashes': {name: digest(ROOT / name) for name in ('scripts/audit_retouchformer_repeat.py',
                               'training/retouchformer_native.py', 'training/retouchformer_reference.py')},
              'limitation': 'Finite repeat audit on one engineering crop. A passing run does not explain an earlier unrecorded discrepancy or prove determinism on all machines/inputs.'}
    (args.output / 'report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps({'strict_repeat_passed': stable, 'forward_calls': calls, 'report_sha256': digest(args.output / 'report.json')}), flush=True)
    if not stable:
        raise ValueError('Repeat audit failed; all completed arrays and state fingerprints are retained.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--model-dir', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--crop', nargs=2, type=int, default=[2300, 800])
    parser.add_argument('--device', choices=('cpu', 'cuda'), required=True)
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--force-fallback', action='store_true')
    parser.add_argument('--dependency-dir', type=Path, action='append', default=[])
    args = parser.parse_args()
    for directory in args.dependency_dir:
        sys.path.insert(0, str(directory.resolve()))
    audit(args)
