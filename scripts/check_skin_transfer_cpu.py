"""Reconstruct a selected local research model and compare real CPU/CUDA crop outputs."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from beautystudio.model_store import ROOT, digest
from training.blemish_candidate import load_detector
from training.partial_skin import load
from training.skin_transfer import DecoderTail, normalized
from training.train_partial_skin import metrics


def check(run, output):
    report_path = run/'report.json'
    report = json.loads(report_path.read_text(encoding='utf-8'))
    manifest_path = ROOT/report['plan']['manifest']
    if digest(manifest_path) != report['manifest_sha256']:
        raise ValueError('Frozen dataset changed.')
    for name, checksum in report['files_sha256'].items():
        if digest(run/name) != checksum:
            raise ValueError('Recorded research output changed.')
    _, samples = load(manifest_path, allow_drafts=True)
    torch.set_num_threads(4)
    model = load_detector(ROOT/report['plan']['model_source']).eval()
    if report['protocol'] == 'scin-linear-convergence-v1':
        checkpoint = torch.load(run/'selected-head.pt', map_location='cpu', weights_only=True)
        model.dc_images_1.load_state_dict(checkpoint['head'], strict=True)
    elif report['protocol'] == 'scin-spatial-decoder-v1':
        checkpoint = torch.load(run/'selected-tail.pt', map_location='cpu', weights_only=True)
        tail = DecoderTail(model)
        tail.load_state_dict(checkpoint['tail'], strict=True)
        tail.install(model)
    else:
        raise ValueError('Unsupported local research model.')
    if checkpoint['plan_sha256'] != report['plan_sha256']:
        raise ValueError('Checkpoint belongs to another plan.')
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    with torch.inference_mode():
        for row, rgb, labels in samples:
            if row['split'] != 'validation':
                continue
            start = time.monotonic()
            probability = model(normalized(rgb, 'cpu')).sigmoid().squeeze().numpy()
            elapsed = time.monotonic()-start
            expected = np.load(run/(row['id']+'-selected.npy'), allow_pickle=False)
            if not np.isfinite(probability).all():
                raise ValueError('Non-finite CPU output.')
            path = output/(row['id']+'-cpu.npy')
            np.save(path, probability)
            difference = np.abs(probability-expected)
            rows.append({'id': row['id'], 'seconds': elapsed,
                         'max_probability_difference': float(difference.max()),
                         'mean_probability_difference': float(difference.mean()),
                         'threshold_disagreements': int(np.sum((probability >= .5) != (expected >= .5))),
                         'cpu_metrics': metrics(probability, labels), 'probability_sha256': digest(path)})
    result = {'source_report_sha256': digest(report_path), 'manifest_sha256': digest(manifest_path),
              'device': 'cpu', 'reference_device': report.get('device', report.get('device_features')),
              'rows': rows, 'bit_exact': all(row['max_probability_difference'] == 0 for row in rows),
              'numeric_tolerance_gate_defined': False, 'expert_verified': False, 'production_enabled': False}
    (output/'report.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps(result))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    check(args.run, args.output)
