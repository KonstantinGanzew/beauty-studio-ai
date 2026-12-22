"""Resumable, target-free local neural feature extraction for the frozen exposure study."""
import argparse
import hashlib
import json
import os
import socket
import time

import numpy as np

from beautystudio.model_store import ROOT, digest
from training.data import local_path, read_mask, read_rgb
from training.intrinsic_features import features
from training.marigold_stable import MarigoldStable


def cache(max_new=None):
    path = ROOT / 'data/examples/intrinsic-field-plan-v1.json'
    plan = json.loads(path.read_text(encoding='utf-8'))
    checksum = digest(path)
    manifest = ROOT / plan['manifest']
    if digest(manifest) != plan['manifest_sha256']:
        raise ValueError('Source manifest changed.')
    for filename, expected in plan['code_sha256'].items():
        if digest(ROOT/filename) != expected:
            raise ValueError('Frozen source changed: '+filename)
    output = ROOT / plan['cache']['directory']
    output.mkdir(exist_ok=True)
    journal = output / 'completed.jsonl'
    rows = [json.loads(line) for line in journal.read_text(encoding='utf-8').splitlines()] if journal.exists() else []
    indexed = {row['id']: row for row in rows}
    expected_ids = {row['id'] for row in plan['samples']}
    if len(indexed) != len(rows) or not indexed.keys() <= expected_ids:
        raise ValueError('Unexpected or duplicate cache journal rows.')
    for row in rows:
        if row['plan_sha256'] != checksum or digest(output/(row['id']+'.npy')) != row['feature_sha256']:
            raise ValueError('Existing feature cache changed.')
    settings = plan['cache']
    connect = socket.socket.connect
    attempts = []
    model = None
    started = time.perf_counter()
    added = 0

    def deny_network(instance, address):
        attempts.append(str(address[0]))
        raise RuntimeError('Network disabled for intrinsic feature extraction.')

    socket.socket.connect = deny_network
    try:
        pending = [row for row in plan['samples'] if row['id'] not in indexed]
        if pending:
            model = MarigoldStable(ROOT / '.artifacts/marigold-audit-v1/model', settings['device'], settings['precision'])
        for row in pending:
            if max_new is not None and added >= max_new:
                break
            # Only the current input and its skin/protection masks are opened here.
            paths = {key: local_path(manifest.parent, row[key]) for key in ('image', 'editable_mask', 'protected_mask')}
            for key, filename in paths.items():
                if digest(filename) != row['files_sha256'][key]:
                    raise ValueError('Frozen input or mask changed: '+row['id'])
            source = read_rgb(paths['image'])
            editable = read_mask(paths['editable_mask'], source.shape[:2])
            protected = read_mask(paths['protected_mask'], source.shape[:2])
            if (editable & protected).any():
                raise ValueError('Protection overlaps editable mask.')
            call_started = time.perf_counter()
            predictions, noises, prediction_hashes = [], [], []
            for seed in settings['seeds']:
                result = model.predict(source, resolution=settings['analysis_resolution'], steps=settings['steps'], seed=seed)
                predictions.append(result)
                noises.append(model.last_noise.copy())
                prediction_hashes.append(hashlib.sha256(result.tobytes()).hexdigest())
            median = np.median(np.stack(predictions), axis=0).astype(np.float32)
            inputs = features(source, median, editable)
            filename = output / (row['id']+'.npy')
            with filename.open('xb') as stream:
                np.save(stream, inputs, allow_pickle=False)
            assert digest(paths['image']) == row['files_sha256']['image']
            record = {'id': row['id'], 'plan_sha256': checksum, 'source_sha256': row['files_sha256']['image'],
                      'feature_sha256': digest(filename), 'seed_prediction_sha256': prediction_hashes,
                      'median_sha256': hashlib.sha256(median.tobytes()).hexdigest(), 'noise': noises,
                      'device': model.device, 'compute_dtype': str(model.pipeline.unet.dtype), 'fallback': model.fallback,
                      'seconds': time.perf_counter()-call_started, 'network_attempts': list(attempts),
                      'target_opened': False}
            with journal.open('a', encoding='utf-8') as stream:
                stream.write(json.dumps(record)+'\n')
                stream.flush()
                os.fsync(stream.fileno())
            rows.append(record)
            added += 1
            if added == 1 or added % 10 == 0:
                print(json.dumps({'completed': len(rows), 'total': len(plan['samples']),
                                  'new_rows': added, 'seconds_this_process': time.perf_counter()-started}), flush=True)
    finally:
        if model is not None:
            model.close()
        socket.socket.connect = connect
        report = {'protocol': plan['protocol'], 'plan_sha256': checksum, 'completed_rows': len(rows),
                  'expected_rows': len(plan['samples']), 'completed': len(rows) == len(plan['samples']),
                  'successful_marigold_calls': len(rows)*len(settings['seeds']),
                  'journal_sha256': digest(journal) if journal.exists() else None,
                  'target_opened': False, 'test_images_opened': False, 'network_attempts_this_process': attempts,
                  'code_sha256': plan['code_sha256']}
        (output/'report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps({'completed': report['completed'], 'completed_rows': len(rows), 'added': added}), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--max-new', type=int)
    args = parser.parse_args()
    if args.max_new is not None and args.max_new < 1:
        parser.error('--max-new must be positive')
    cache(args.max_new)
