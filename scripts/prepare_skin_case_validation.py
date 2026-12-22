"""Freeze five case-held-out development runs before any new fitting."""
import json

from beautystudio.model_store import ROOT, digest
from training.partial_skin import load
from training.skin_case_folds import make_folds


def main():
    previous_path = ROOT / 'runs/scin-context-training-v1/report.json'
    previous = json.loads(previous_path.read_text(encoding='utf-8'))
    manifest_path = ROOT / previous['plan']['manifest']
    assert digest(manifest_path) == previous['manifest_sha256']
    _, samples = load(manifest_path, allow_drafts=True)
    rows = [{key: row[key] for key in ('id', 'case_id', 'source_image_sha256')} |
            {'candidate_pixels': int((labels == 1).sum()), 'retained_pixels': int((labels == 0).sum()),
             'original_split': row['split']} for row, _, labels in samples]
    plan = {key: previous['plan'][key] for key in ('manifest', 'manifest_sha256', 'model_source', 'trainable_parameters',
            'learning_rate', 'weight_decay', 'steps', 'evaluate_every', 'seed', 'gates', 'threshold', 'views', 'optimizer',
            'halo', 'cached_full_logit_tolerance', 'selected_cached_probability_tolerance')}
    plan.update(protocol='scin-case-held-out-v1', split_seed=20261222, folds=make_folds(rows), samples=rows,
                reference_report=previous_path.relative_to(ROOT).as_posix(), reference_report_sha256=digest(previous_path),
                baseline_reproduction_probability_tolerance=0.000001,
                initialization='Every fold starts at the same published ModelScope tail, never at a previously fitted fold or the selected 17-case checkpoint.',
                selection='Train on 13 cases; choose earliest minimum balanced BCE over steps 0,100,...,2000 on three inner-validation cases. Four held-out cases evaluated only after selection; each source case held out once.',
                cache='Shared frozen-backbone features from all five input views; no learned normalization or batch statistics across cases. Only the indexed training tensors are passed to optimization; only inner validation tensors determine selection.',
                reporting='Report every fold and pooled held-out predictions, plus per-case macro metrics. Do not select a winning fold, threshold or new hyperparameters from held-out results.',
                limitations='Development cross-validation of the same twenty previously seen case images and assistant drafts. Earlier architecture decisions used this dataset. Not an independent external test, expert assessment or confirmed person-disjoint split.',
                expert_verified=False, independent_external_test=False, production_enabled=False,
                reserved_test_pixels_read=False,
                code_sha256={name: digest(ROOT / name) for name in (
                    'training/skin_case_folds.py', 'training/train_skin_case_validation.py',
                    'training/skin_context.py', 'training/skin_context_decoder.py', 'training/skin_augmentation.py',
                    'training/skin_transfer.py', 'training/partial_skin.py', 'training/data.py',
                    'training/blemish_candidate.py', 'training/blemish_network.py', 'training/train_partial_skin.py')})
    target = ROOT / 'data/examples/scin-case-held-out-plan-v1.json'
    with target.open('x', encoding='utf-8') as stream:
        json.dump(plan, stream, indent=2)
    print(json.dumps({'plan': target.relative_to(ROOT).as_posix(), 'sha256': digest(target), 'folds': plan['folds']}))


if __name__ == '__main__':
    main()
