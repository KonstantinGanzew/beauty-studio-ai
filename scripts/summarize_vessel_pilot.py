"""Build a provenance-checked, photo-free record of the first vessel experiment."""
import argparse
import json
from pathlib import Path

from beautystudio.model_store import ROOT, digest
from training.train_vessels import metrics


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def summarize(run, review_dir, runtime_dir, output):
    trained, history = read(run / 'report.json'), read(run / 'history.json')
    review, runtime = read(review_dir / 'report.json'), read(runtime_dir / 'report.json')
    card = read(run / 'onnx-last/model-card.json')
    if review['model_sha256'] != card['sha256'] or runtime['model_sha256'] != card['sha256']:
        raise ValueError('Runtime evidence belongs to a different model.')
    if digest(run / 'onnx-last/vessels.onnx') != card['sha256'] or digest(run / 'last.pt') != card['source_checkpoint_sha256']:
        raise ValueError('Model/checkpoint digest mismatch.')
    for key, path in [('manifest_sha256', run / 'source-manifest.json'),
                      ('annotation_sha256', run / 'partial-annotations.json')]:
        if digest(path) != trained[key] or review[key] != trained[key] or card['configuration'][key] != trained[key]:
            raise ValueError('Training and evaluation data provenance mismatch.')
    for name, sha in trained['source_hashes_at_run'].items():
        if digest(ROOT / name) != sha or digest(run / 'source-snapshot' / name) != sha:
            raise ValueError('Source snapshot differs from the executed training code.')
    for split in ('train', 'val'):
        for threshold in ('0.5', '0.9', '0.95'):
            actual = metrics([p['thresholds'][threshold] for p in review['patches'] if p['split'] == split])
            if actual != review['aggregates'][split][threshold]:
                raise ValueError('Per-patch metrics do not reproduce the aggregate.')
    if not (trained['best_step'] == review['lowest_validation_loss_step']
            and trained['steps_completed'] == history[-1]['step'] == card['checkpoint_step'] == review['checkpoint_step']):
        raise ValueError('Checkpoint selection evidence mismatch.')
    report = {'protocol': 'partial-vessel-pilot-summary-v1', 'checked_on': '2026-12-22',
              'parameters': trained['parameters'], 'optimizer_steps': trained['steps_completed'],
              'training_sources': trained['training_sources'], 'validation_sources': trained['validation_sources'],
              'training_elapsed_seconds_excluding_setup': history[-1]['elapsed_seconds'],
              'manifest_sha256': trained['manifest_sha256'], 'annotation_sha256': trained['annotation_sha256'],
              'source_hashes_at_run': trained['source_hashes_at_run'],
              'lowest_validation_loss_step': trained['best_step'],
              'initial_validation': history[0]['validation'], 'last_cuda_validation': history[-1]['validation'],
              'inspected_checkpoint': 'last.pt; explicit diagnostic export, not promotion of best.pt',
              'onnx': {'sha256': card['sha256'], 'bytes': card['bytes'], 'torch_onnx_checks': card['torch_onnx_checks']},
              'cpu_real_crop_metrics': review['aggregates'], 'runtime': runtime,
              'real_crop_parity': {key: max(p[key] for p in review['patches']) for key in
                                   ('torch_onnx_max_absolute_error', 'cpu_auto_max_absolute_error')},
              'threshold_disagreement_pixels': {key: {t: sum(p[key][t] for p in review['patches'])
                                                     for t in ('0.5', '0.9', '0.95')} for key in
                                                ('cpu_auto_threshold_differing_pixels', 'torch_onnx_threshold_differing_pixels')},
              'training_performed': True, 'expert_labels': False, 'subject_disjointness_verified': False,
              'reserved_source_loaded': False, 'independent_test_performed': False, 'production_enabled': False,
              'rgb_retouched': False, 'professional_quality_evaluated': False,
              'finding': 'On validation, the model selects extensive sclera rather than isolated thin vessels. '
              'Unknown pixels cannot be scored; even labelled retained regions produce false positives. '
              'The declared validation-loss criterion kept the untrained step-zero checkpoint. '
              'The trained final checkpoint is retained only for failure analysis.',
              'limitations': review['limitations']}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, allow_nan=False), encoding='utf-8')
    print(json.dumps({'steps': report['optimizer_steps'], 'lowest_loss_step': report['lowest_validation_loss_step'],
                      'source_provenance_verified': True, 'production_enabled': False}))
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--review', type=Path, required=True)
    parser.add_argument('--runtime', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    summarize(args.run, args.review, args.runtime, args.output)
