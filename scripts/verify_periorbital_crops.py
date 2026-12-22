"""Check publisher PyTorch/ONNX/DirectML on real eye crops, without quality claims."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from beautystudio.model_store import digest
from training.periorbital import PeriorbitalCandidate, prepare_eye_tensor
from training.periorbital_export import Probabilities, load_network


def verify(args):
    if args.output.exists() or not args.inputs:
        raise ValueError('Provide real crops and a new output directory.')
    torch.set_num_threads(4)
    reference = Probabilities(load_network(args.source / 'combine.pth')).eval()
    cpu = PeriorbitalCandidate(args.model_dir, 'cpu')
    automatic = PeriorbitalCandidate(args.model_dir, 'auto')
    records = []
    try:
        for path in args.inputs:
            with Image.open(path) as image:
                if image.mode != 'RGB':
                    raise ValueError('Expected an RGB analysis crop.')
                pixels = np.array(image)
            tensor = prepare_eye_tensor(pixels)
            with torch.inference_mode():
                expected = reference(torch.from_numpy(tensor)).numpy()
            actual, gpu = cpu.predict_tensor(tensor), automatic.predict_tensor(tensor)
            torch_error = float(np.abs(expected - actual).max())
            device_error = float(np.abs(actual - gpu).max())
            if max(torch_error, device_error) > 1e-4:
                raise ValueError('Real-crop numerical equivalence failed.')
            records.append({'crop_sha256': digest(path), 'width': pixels.shape[1], 'height': pixels.shape[0],
                            'torch_onnx_max_absolute_error': torch_error, 'cpu_auto_max_absolute_error': device_error,
                            'torch_cpu_argmax_disagreements': int((expected.argmax(1) != actual.argmax(1)).sum()),
                            'cpu_auto_argmax_disagreements': int((actual.argmax(1) != gpu.argmax(1)).sum()),
                            'cpu_auto_sclera_095_disagreements': int(((actual[:, 2] >= .95) != (gpu[:, 2] >= .95)).sum())})
        report = {'protocol': 'nahass-real-crop-numerical-parity-v1', 'model_sha256': cpu.card['sha256'],
                  'providers': automatic.session.get_providers(), 'fallback': automatic.fallback,
                  'crops': records, 'quality_evaluation': False, 'production_enabled': False}
        args.output.mkdir(parents=True)
        (args.output / 'report.json').write_text(json.dumps(report, indent=2, allow_nan=False), encoding='utf-8')
        print(json.dumps(report))
        return report
    finally:
        cpu.close()
        automatic.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--model-dir', type=Path, required=True)
    parser.add_argument('--inputs', type=Path, nargs='+', required=True)
    parser.add_argument('--output', type=Path, required=True)
    verify(parser.parse_args())
