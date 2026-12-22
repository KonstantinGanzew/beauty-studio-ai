"""CPU/DirectML, fallback and native-pixel checks for the pinned ViTMatte export."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image

from beautystudio.imaging import load_rgb
from beautystudio.model_store import digest
from training.trimap_matting import MODEL_SHA256, TrimapMatte, prepare_tensor


def verify(args):
    report = json.loads((args.review / 'report.json').read_text(encoding='utf-8'))
    source_sha = digest(args.input)
    if report['source_sha256'] != source_sha or report['vitmatte_sha256'] != MODEL_SHA256:
        raise ValueError('Native review/source mismatch.')
    source, _ = load_rgb(args.input)
    x0, y0, x1, y1 = report['bounds']
    source = source[y0:y1, x0:x1]
    trimap_path = args.review / 'trimap.png'
    if digest(trimap_path) != report['trimap_sha256']:
        raise ValueError('Native trimap has changed.')
    with Image.open(trimap_path) as image:
        trimap = np.asarray(image).copy()
    args.output.mkdir(parents=True, exist_ok=False)
    cpu, auto = TrimapMatte(args.model_dir / 'model.onnx', 'cpu'), TrimapMatte(args.model_dir / 'model.onnx', 'auto')
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.enable_mem_pattern = False
    options.enable_profiling = True
    options.profile_file_prefix = str(args.output / 'execution')
    profiler = ort.InferenceSession(str(cpu.path), options, providers=auto.session.get_providers())
    rows = []
    try:
        for bounds in args.crop:
            x0, y0, x1, y1 = bounds
            if not (0 <= x0 < x1 <= source.shape[1] and 0 <= y0 < y1 <= source.shape[0]):
                raise ValueError('Native test crop is out of bounds.')
            tensor = prepare_tensor(source[y0:y1, x0:x1], trimap[y0:y1, x0:x1])
            expected, actual = cpu.predict_tensor(tensor), auto.predict_tensor(tensor)
            profiled = profiler.run(['alphas'], {'pixel_values': tensor})[0]
            difference = float(np.abs(expected - actual).max())
            if difference > 1e-4 or np.abs(actual - profiled).max() > 1e-4:
                raise ValueError('Native CPU/DirectML discrepancy exceeds the predeclared 1e-4 tolerance.')
            rows.append({'bounds': bounds, 'tensor_shape': list(tensor.shape), 'max_absolute_error': difference,
                         'mean_absolute_error': float(np.abs(expected - actual).mean()),
                         'threshold_05_differing_pixels': int(((expected >= .5) != (actual >= .5)).sum())})
        events = json.loads(Path(profiler.end_profiling()).read_text(encoding='utf-8'))
        providers = Counter(event.get('args', {}).get('provider') for event in events
                            if event.get('cat') == 'Node' and event.get('args', {}).get('provider'))
        fallback = 'DirectML unavailable; simulation not applicable'
        if 'DmlExecutionProvider' in auto.session.get_providers():
            class FailedSession:
                def get_providers(self):
                    return ['DmlExecutionProvider', 'CPUExecutionProvider']

                def run(self, *args):
                    raise RuntimeError('simulated GPU failure')
            auto.session = FailedSession()
            recovered = auto.predict_tensor(tensor)
            if not np.array_equal(recovered, expected) or auto.session.get_providers() != ['CPUExecutionProvider']:
                raise ValueError('CPU recovery did not reproduce exact CPU probabilities.')
            fallback = 'simulated GPU failure recovered exact CPU probabilities'
        if digest(args.input) != source_sha:
            raise ValueError('Source file changed during verification.')
        result = {'protocol': 'native-hair-runtime-v1', 'vitmatte_sha256': MODEL_SHA256,
                  'source_sha256': source_sha, 'source_unchanged': True, 'cases': rows,
                  'profile_node_events_by_provider': dict(providers), 'fallback': fallback,
                  'pytorch_onnx_parity_verified': False, 'professional_quality_verified': False}
        (args.output / 'report.json').write_text(json.dumps(result, indent=2, allow_nan=False), encoding='utf-8')
        print(json.dumps(result))
    finally:
        cpu.close()
        auto.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--review', type=Path, required=True)
    parser.add_argument('--model-dir', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--crop', nargs=4, type=int, action='append', required=True)
    verify(parser.parse_args())
