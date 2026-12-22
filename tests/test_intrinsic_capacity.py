import pytest

from scripts.diagnose_intrinsic_learning import load_selected, select_train


def rows(subject, split='train'):
    return [{'id': f'{subject}-{index}', 'subject_id': subject, 'split': split,
             'pair_kind': 'identity' if index == 0 else 'correction'} for index in range(5)]


def test_capacity_subset_is_fixed_by_training_ids_and_keeps_all_variants():
    samples = rows('z')+rows('a', 'validation')+rows('b')+rows('c', 'test')+rows('y')
    selected = select_train(samples, 2)
    assert {row['subject_id'] for row in selected} == {'b', 'y'}
    assert len(selected) == 10 and all(row['split'] == 'train' for row in selected)
    assert selected == select_train(samples, 2)
    with pytest.raises(ValueError, match='non-training'):
        select_train(samples+rows('b', 'validation'), 2)


def test_capacity_rejects_incomplete_pair_groups_and_invalid_counts():
    with pytest.raises(ValueError, match='four corrections'):
        select_train(rows('a')[:-1], 1)
    for count in (0, -1, True, 1.5, 2):
        with pytest.raises(ValueError):
            select_train(rows('a'), count)


def test_capacity_refuses_validation_or_test_before_any_file_access(monkeypatch):
    import scripts.diagnose_intrinsic_learning as diagnostic

    def forbidden(*args, **kwargs):
        raise AssertionError('No file should be read for a forbidden cohort.')

    monkeypatch.setattr(diagnostic, 'digest', forbidden)
    for split in ('validation', 'test'):
        with pytest.raises(ValueError, match='training rows only'):
            load_selected({}, rows('a', split))
