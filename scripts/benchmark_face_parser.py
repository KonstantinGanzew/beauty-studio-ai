"""Compare real RGB portrait logits and profile actual DirectML graph execution."""
import argparse
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np
import onnxruntime as ort

from beautystudio.face_parser import FaceParser
from beautystudio.imaging import load_rgb


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-dir', type=Path, required=True)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        raise ValueError('Output must be new or empty.')
    if 'DmlExecutionProvider' not in ort.get_available_providers():
        raise ValueError('DirectML required for this comparison.')
    args.output.mkdir(parents=True, exist_ok=True)
    source, _ = load_rgb(args.input)
    cpu, gpu = FaceParser(args.model_dir, 'cpu'), FaceParser(args.model_dir, 'cpu')
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    options.enable_mem_pattern = False
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.enable_profiling = True
    options.profile_file_prefix = str(args.output / 'directml')
    gpu.session = ort.InferenceSession(str(cpu.path), options,
                                      providers=['DmlExecutionProvider', 'CPUExecutionProvider'])
    runs = []
    for repetition in range(3):
        started = time.perf_counter()
        a = cpu.logits(source)
        cpu_seconds = time.perf_counter() - started
        started = time.perf_counter()
        b = gpu.logits(source)
        gpu_seconds = time.perf_counter() - started
        error = float(np.abs(a - b).max())
        assert error < .005 and gpu.fallback is None
        runs.append(dict(repetition=repetition, warm=repetition > 0, cpu_seconds=cpu_seconds,
                         directml_seconds=gpu_seconds, max_absolute_logit_error=error,
                         class_disagreement_pixels=int(np.count_nonzero(a.argmax(-1) != b.argmax(-1)))))
    profile = Path(gpu.session.end_profiling())
    counts = dict(Counter(item.get('args', {}).get('provider') for item in json.loads(profile.read_text())
                          if item.get('args', {}).get('provider')))
    assert counts.get('DmlExecutionProvider', 0) > 0
    report = dict(model_sha256=cpu.card['sha256'], runs=runs, profile_kernel_counts=counts,
                  session_initialization_excluded=True, includes_preprocessing=True,
                  limitations='One portrait, fixed 1024 input; not a full pipeline benchmark or quality test.')
    (args.output / 'report.json').write_text(json.dumps(report, indent=2))
    cpu.close()
    gpu.close()
    print(json.dumps(report))


if __name__ == '__main__':
    main()
