"""Verify actual portrait matting CPU/DirectML and stateless hair inference."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image

from beautystudio.imaging import load_rgb
from beautystudio.model_store import digest
from training.hair_analysis import HAIR_SHA256, MODNET_SHA256, HairProbability, PortraitMatte, prepare_matte_tensor


def verify(model_dir, inputs, output):
    output.mkdir(parents=True, exist_ok=False)
    cpu, automatic = PortraitMatte(model_dir / 'model.onnx', 'cpu'), PortraitMatte(model_dir / 'model.onnx', 'auto')
    hair = HairProbability(model_dir / 'hair_segmenter.tflite')
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.enable_mem_pattern = False
    options.enable_profiling = True
    options.profile_file_prefix = str(output / 'execution')
    profiler = ort.InferenceSession(str(cpu.path), options, providers=automatic.session.get_providers())
    records = []
    try:
        for path in inputs:
            sha = digest(path)
            source, _ = load_rgb(path)
            tensor = prepare_matte_tensor(source)
            expected, actual = cpu.predict_tensor(tensor), automatic.predict_tensor(tensor)
            profiled = profiler.run(['output'], {'input': tensor})[0]
            difference = float(np.abs(expected - actual).max())
            if difference > 1e-4 or np.abs(actual - profiled).max() > 1e-4:
                raise ValueError('Matting CPU/DirectML equivalence exceeded the declared tolerance.')
            first_hair = hair.predict(source)
            hair.predict(np.zeros((64, 96, 3), np.uint8))
            repeated_hair = hair.predict(source)
            if not np.array_equal(first_hair, repeated_hair):
                raise ValueError('Image-mode hair inference retained state between different photographs.')
            with Image.open(path) as image:
                size = list(image.size)
            if digest(path) != sha:
                raise ValueError('Source file changed during runtime verification.')
            records.append({'source_sha256': sha, 'source_size': size, 'tensor_shape': list(tensor.shape),
                            'cpu_auto_max_absolute_error': difference,
                            'cpu_auto_mean_absolute_error': float(np.abs(expected - actual).mean()),
                            'threshold_05_differing_pixels': int(((expected >= .5) != (actual >= .5)).sum()),
                            'hair_image_mode_stateless_exact': True, 'source_file_unchanged': True})
        events = json.loads(Path(profiler.end_profiling()).read_text(encoding='utf-8'))
        providers = Counter(event.get('args', {}).get('provider') for event in events
                            if event.get('cat') == 'Node' and event.get('args', {}).get('provider'))
        fallback = 'not applicable: DirectML unavailable'
        if 'DmlExecutionProvider' in automatic.session.get_providers():
            class FailedSession:
                def get_providers(self):
                    return ['DmlExecutionProvider', 'CPUExecutionProvider']

                def run(self, *args, **kwargs):
                    raise RuntimeError('simulated GPU failure')

            automatic.session = FailedSession()
            recovered = automatic.predict_tensor(tensor)
            if not np.array_equal(recovered, expected) or automatic.session.get_providers() != ['CPUExecutionProvider']:
                raise ValueError('CPU recovery did not reproduce exact CPU probabilities.')
            fallback = 'passed: simulated GPU execution failure recovered exact CPU output'
        report = {'protocol': 'hair-runtime-v1', 'modnet_sha256': MODNET_SHA256, 'hair_sha256': HAIR_SHA256,
                  'cases': records, 'profile_node_events_by_provider': dict(providers), 'fallback': fallback,
                  'pytorch_onnx_parity_verified': False, 'model_source': 'Pinned published Xenova MODNet ONNX conversion.',
                  'rgb_processing_performed': False, 'professional_quality_evaluated': False, 'production_enabled': False}
        (output / 'report.json').write_text(json.dumps(report, indent=2, allow_nan=False), encoding='utf-8')
        print(json.dumps(report))
        return report
    finally:
        cpu.close()
        automatic.close()
        hair.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-dir', type=Path, required=True)
    parser.add_argument('--input', type=Path, action='append', required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    verify(args.model_dir, args.input, args.output)
