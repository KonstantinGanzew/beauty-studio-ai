"""Audit the frozen feature cohort, sampling, initial weights and completed validation artifacts."""
import hashlib
import json
from collections import Counter

import numpy as np
import torch

from beautystudio.model_store import ROOT, digest
from training.intrinsic_field_net import IntrinsicFieldNet
from training.train_intrinsic_fields import state_digest, subject_batches


def summarize():
    plan_path = ROOT/'data/examples/intrinsic-field-plan-v1.json'
    plan = json.loads(plan_path.read_text(encoding='utf-8'))
    plan_sha = digest(plan_path)
    assert plan_sha == 'e1293d612eddca12f06b89e09f855ca20a7b065ddd792c180a8bc3f5e59d9f22'
    run = ROOT/'runs/intrinsic-field-learning-v1'
    training_path = run/'report.json'
    training = json.loads(training_path.read_text(encoding='utf-8'))
    assert training['completed'] and training['plan_sha256'] == plan_sha
    assert not training['network_attempts'] and not training['test_inference']
    for path, checksum in training['code_sha256'].items():
        assert digest(ROOT/path) == checksum
    cache = ROOT/plan['cache']['directory']
    cache_report_path = cache/'report.json'
    cache_report = json.loads(cache_report_path.read_text(encoding='utf-8'))
    assert digest(cache_report_path) == training['cache_report_sha256']
    assert cache_report['completed'] and cache_report['completed_rows'] == 2688
    assert cache_report['successful_marigold_calls'] == 8064
    assert digest(cache/'completed.jsonl') == cache_report['journal_sha256']
    journal = [json.loads(line) for line in (cache/'completed.jsonl').read_text(encoding='utf-8').splitlines()]
    indexed = {row['id']: row for row in journal}
    assert len(indexed) == len(journal) == len(plan['samples'])
    devices = Counter()
    noise = {seed: set() for seed in plan['cache']['seeds']}
    for row in plan['samples']:
        item = indexed[row['id']]
        assert item['plan_sha256'] == plan_sha
        assert item['source_sha256'] == row['files_sha256']['image']
        assert digest(cache/(row['id']+'.npy')) == item['feature_sha256']
        assert not item['target_opened'] and not item['network_attempts']
        assert len(item['seed_prediction_sha256']) == 3
        assert [entry['seed'] for entry in item['noise']] == plan['cache']['seeds']
        for entry in item['noise']:
            assert entry['shape'] == [1, 12, 48, 48]
            noise[entry['seed']].add(entry['float32_sha256'])
        devices[item['device']+'/'+item['compute_dtype']] += 1
    assert all(len(value) == 1 for value in noise.values())
    settings = plan['training']
    groups = subject_batches(plan['samples'])
    rng = np.random.default_rng(settings['seed'])
    schedule = hashlib.sha256()
    seen = np.zeros(len(plan['samples']), np.int64)
    for _ in range(settings['steps']):
        batch = []
        for position in rng.integers(0, len(groups), settings['subjects_per_batch']):
            identity, corrections = groups[position]
            batch.extend((identity, corrections[int(rng.integers(len(corrections)))]))
        schedule.update(np.asarray(batch, np.int64).tobytes())
        np.add.at(seen, batch, 1)
    assert all(row['split'] == 'train' for index, row in enumerate(plan['samples']) if seen[index])
    subjects_seen = len({row['subject_id'] for index, row in enumerate(plan['samples']) if seen[index]})
    with torch.random.fork_rng():
        torch.manual_seed(settings['seed'])
        initial = state_digest(IntrinsicFieldNet())
    for item in training['variants']:
        assert item['steps_completed'] == settings['steps']
        assert item['sample_schedule_sha256'] == schedule.hexdigest()
        assert item['initial_state_sha256'] == initial
        assert item['training_subjects_seen'] == subjects_seen
        assert item['training_pairs_seen'] == np.count_nonzero(seen)
        assert item['validation_samples_used_by_optimizer'] == 0
        variant = run/item['variant']
        for filename, key in (('best.pt', 'checkpoint_sha256'), ('history.json', 'history_sha256'),
                              ('validation-fields.npy', 'validation_fields_sha256')):
            assert digest(variant/filename) == item[key]
    verification_path = ROOT/'.artifacts/intrinsic-field-verification-v1/report.json'
    verification = json.loads(verification_path.read_text(encoding='utf-8'))
    assert verification['training_report_sha256'] == digest(training_path)
    assert all(item['metrics_recomputed_exactly'] for item in verification['comparisons'])
    gallery_path = ROOT/'.artifacts/intrinsic-learning-review-v1/report.json'
    gallery = json.loads(gallery_path.read_text(encoding='utf-8'))
    assert gallery['training_report_sha256'] == digest(training_path)
    assert gallery['verification_report_sha256'] == digest(verification_path)
    browser_path = ROOT/'.artifacts/intrinsic-learning-browser-v1/report.json'
    browser = json.loads(browser_path.read_text(encoding='utf-8'))
    assert browser['gallery_report_sha256'] == digest(gallery_path)
    assert browser['pages_loaded'] == 33 and browser['images_loaded'] == 1056
    assert not browser['javascript_errors'] and not browser['external_requests']
    result = {'protocol': plan['protocol'], 'plan_sha256': plan_sha,
              'training_report_sha256': digest(training_path), 'training': training,
              'cache_report_sha256': digest(cache_report_path), 'cached_inputs': len(journal),
              'successful_marigold_calls': 8064, 'feature_devices': dict(devices),
              'initial_noise_sha256_by_seed': {str(seed): next(iter(values)) for seed, values in noise.items()},
              'initial_weights_independently_recomputed': True,
              'training_sample_schedule_independently_recomputed': True,
              'actual_training_subjects_seen': subjects_seen, 'actual_training_pairs_seen': int(np.count_nonzero(seen)),
              'verification_report_sha256': digest(verification_path), 'verification': verification,
              'gallery_report_sha256': digest(gallery_path), 'browser_report_sha256': digest(browser_path),
              'browser': browser, 'professional_quality_verified': False, 'production_enabled': False,
              'test_inference': False, 'photoshop_2021_runtime_verified': False,
              'new_photoshop_processing_test': False, 'full_resolution_correction_tested': False}
    output = ROOT/'docs/results/intrinsic-learning-v1.json'
    with output.open('x', encoding='utf-8') as stream:
        json.dump(result, stream, indent=2)
    print(json.dumps({'summary_sha256': digest(output), 'subjects_seen': subjects_seen,
                      'gate_passed': {item['variant']: item['metrics']['passed'] for item in training['variants']},
                      'browser_images': 1056}))


if __name__ == '__main__':
    summarize()
