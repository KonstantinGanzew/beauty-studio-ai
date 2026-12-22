"""Freeze the full existing train/validation cohort and an RGB/intrinsic ablation."""
import json
from collections import Counter

from beautystudio.model_store import ROOT, digest
from training.data import local_path


def prepare():
    path = ROOT / 'data/local/portrait-dodge-burn-mixture-v2/manifest.json'
    checksum = '28c54243544729126988ece024e620b5cb98e38083af004eb6e150383a47007d'
    if digest(path) != checksum:
        raise ValueError('Existing frozen paired manifest changed.')
    data = json.loads(path.read_text(encoding='utf-8'))
    groups = {split: {row['subject_id'] for row in data['samples'] if row['split'] == split}
              for split in ('train', 'validation', 'test')}
    assert [len(groups[split]) for split in groups] == [512, 32, 32]
    assert not (groups['train'] & groups['validation'] or groups['train'] & groups['test'] or groups['validation'] & groups['test'])
    hashed, selected = {}, []
    for row in data['samples']:
        if row['split'] == 'test':
            continue  # Do not open held-out images, targets or masks.
        item = {key: row[key] for key in ('id', 'subject_id', 'split', 'pair_kind', 'image', 'target', 'editable_mask', 'protected_mask')}
        item['files_sha256'] = {}
        for key in ('image', 'target', 'editable_mask', 'protected_mask'):
            filename = row[key]
            if filename not in hashed:
                hashed[filename] = digest(local_path(path.parent, filename))
            item['files_sha256'][key] = hashed[filename]
        selected.append(item)
    code = ['training/intrinsic_features.py', 'training/intrinsic_field_net.py',
            'training/marigold_stable.py', 'training/marigold_reference.py', 'scripts/cache_intrinsic_fields.py']
    plan = {'protocol': 'intrinsic-field-learning-v1', 'manifest': path.relative_to(ROOT).as_posix(),
            'manifest_sha256': checksum, 'dataset': data['dataset'], 'samples': selected,
            'counts': dict(Counter(row['split']+'-'+row['pair_kind'] for row in selected)),
            'subjects': {key: len(value) for key, value in groups.items()},
            'cache': {'directory': '.artifacts/intrinsic-field-cache-v1', 'analysis_resolution': 384,
                      'steps': 4, 'seeds': [42, 43, 44], 'aggregation': 'componentwise median',
                      'feature_channels': 15, 'feature_size': 96, 'dtype': 'float32',
                      'device': 'auto', 'precision': 'auto', 'target_available_to_feature_extractor': False},
            'training': {'variants': ['rgb-control', 'rgb-intrinsic'], 'steps': 2000, 'evaluate_every': 100,
                         'seed': 42, 'learning_rate': .001, 'weight_decay': .0001,
                         'subjects_per_batch': 4, 'pairing': 'one identity and one random correction per subject',
                         'field_limit_ev': .8, 'loss': 'balanced changed/unchanged squared field + 0.001 total variation',
                         'selection': 'lowest mean validation field loss; earliest step on ties',
                         'identical_initial_weights_and_sampling': True},
            'gates': {'mean_correction_error_improvement_min': .1, 'mean_identity_rgb8_change_max': .5,
                      'worst_identity_mean_rgb8_change_max': 1., 'outside_and_protected_max_error': 0},
            'code_sha256': {name: digest(ROOT/name) for name in code},
            'test_policy': 'No test image access or inference in this experiment. Validation was used in earlier experiments.',
            'training_scope': 'Own exposure decoder only; pretrained Marigold remains frozen.',
            'professional_targets': False, 'new_photographs': 0, 'production_enabled': False}
    output = ROOT / 'data/examples/intrinsic-field-plan-v1.json'
    with output.open('x', encoding='utf-8') as stream:
        json.dump(plan, stream, indent=2)
    print(json.dumps({'plan_sha256': digest(output), 'samples': len(selected), 'subjects': plan['subjects']}))


if __name__ == '__main__':
    prepare()
