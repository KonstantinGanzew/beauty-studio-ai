"""Measure reference CPU/CUDA agreement on one local RGB8 fixture."""
import argparse
import gc
import json
from pathlib import Path
import socket
import sys
import time

import numpy as np
from PIL import Image

from beautystudio.imaging import png_bit_depth
from beautystudio.model_store import ROOT, digest
from training.retouchformer_reference import CATALOG, RetouchFormerReference, output_rgb


def verify(model_directory, source_path, output, devices):
    import torch

    if output.exists() or len(set(devices)) != len(devices):
        raise ValueError('Use a new report directory and distinct devices.')
    if png_bit_depth(source_path) != 8:
        raise ValueError('Runtime fixture must be RGB8.')
    with Image.open(source_path) as image:
        source = np.asarray(image.convert('RGB'))
    if source.shape != (512, 512, 3):
        raise ValueError('Runtime comparison requires an existing 512x512 fixture; no resizing.')
    source_hash = digest(source_path)
    output.mkdir(parents=True)
    torch.set_num_threads(2)
    torch.manual_seed(42)
    records, arrays, images, attempts = [], {}, {}, []
    original_connect = socket.socket.connect

    def deny_network(instance, address):
        attempts.append(str(address[0]))
        raise RuntimeError('Network is disabled during model loading and inference.')

    socket.socket.connect = deny_network
    try:
        for device in devices:
            loaded = time.perf_counter()
            candidate = RetouchFormerReference(model_directory, device)
            load_seconds = time.perf_counter()-loaded
            tensor = torch.from_numpy(source.copy()).permute(2, 0, 1).unsqueeze(0).to(device).float()/127.5-1
            if device == 'cuda':
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
            started = time.perf_counter()
            with torch.inference_mode():
                prediction, attention = candidate.model(tensor)
                array = prediction.cpu().numpy()
            seconds = time.perf_counter()-started
            image = output_rgb(array, (0, 0, 512, 512))
            arrays[device], images[device] = array, image
            Image.fromarray(image).save(output / (device+'.png'))
            np.save(output / (device+'.npy'), array, allow_pickle=False)
            record = {'device': device, 'load_seconds': load_seconds, 'inference_seconds': seconds,
                      'state_entries': candidate.state_entries, 'parameters': candidate.parameters,
                      'raw_min': float(array.min()), 'raw_max': float(array.max()),
                      'peak_allocated_bytes': torch.cuda.max_memory_allocated() if device == 'cuda' else None,
                      'image_sha256': digest(output / (device+'.png')),
                      'tensor_sha256': digest(output / (device+'.npy'))}
            records.append(record)
            print(json.dumps(record), flush=True)
            del candidate, tensor, prediction, attention
            gc.collect()
            if device == 'cuda':
                torch.cuda.empty_cache()
    finally:
        socket.socket.connect = original_connect
    comparison = None
    if 'cpu' in arrays and 'cuda' in arrays:
        difference = np.abs(arrays['cpu']-arrays['cuda'])
        rgb_difference = np.abs(images['cpu'].astype(np.int16)-images['cuda'].astype(np.int16))
        comparison = {'raw_max_difference': float(difference.max()), 'raw_mean_difference': float(difference.mean()),
                      'rgb8_max_difference': int(rgb_difference.max()),
                      'rgb8_changed_channel_values': int(np.count_nonzero(rgb_difference)),
                      'bit_exact': bool(not difference.any())}
    if digest(source_path) != source_hash:
        raise ValueError('Source fixture changed during evaluation.')
    report = {'protocol': 'retouchformer-runtime-v1', 'catalog_sha256': digest(CATALOG),
              'source_sha256': source_hash, 'source_unchanged': True, 'records': records,
              'comparison': comparison, 'network_attempts': attempts, 'torch': torch.__version__,
              'source_hashes': {p: digest(ROOT / p) for p in ('scripts/verify_retouchformer.py', 'training/retouchformer_reference.py')},
              'production_enabled': False, 'quality_evaluated': False,
              'limitation': 'One RGB8 engineering fixture; agreement does not prove retouch quality or general CPU/CUDA equivalence.'}
    (output / 'report.json').write_text(json.dumps(report, indent=2, allow_nan=False), encoding='utf-8')
    print(json.dumps({'comparison': comparison, 'network_attempts': len(attempts)}))
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-dir', type=Path, required=True)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--devices', choices=('cpu', 'cuda'), nargs='+', default=['cpu', 'cuda'])
    parser.add_argument('--dependency-dir', type=Path, action='append', default=[])
    args = parser.parse_args()
    for path in args.dependency_dir:
        sys.path.insert(0, str(path.resolve()))
    verify(args.model_dir, args.input, args.output, args.devices)
