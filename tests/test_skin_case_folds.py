import copy

import pytest

from training.skin_case_folds import make_folds, validate_folds


def rows():
    return [{'id': f'case-{i:02}', 'case_id': str(i), 'source_image_sha256': f'{i:064x}',
             'candidate_pixels': 10 if i < 14 else 0, 'retained_pixels': 20} for i in range(20)]


def test_case_folds_partition_roles_and_cover_each_case_once():
    source = rows()
    folds = make_folds(source)
    assert make_folds(list(reversed(source))) == folds
    assert sorted(name for fold in folds for name in fold['held_out']) == sorted(row['id'] for row in source)
    for fold in folds:
        assert len(set(fold['train']) | set(fold['validation']) | set(fold['held_out'])) == 20
        assert set(fold['train']).isdisjoint(fold['held_out'])
        assert set(fold['validation']).isdisjoint(fold['held_out'])
    assert make_folds(source, seed=13) != folds


@pytest.mark.parametrize('key', ['case_id', 'source_image_sha256'])
def test_duplicate_cases_or_images_are_rejected(key):
    source = rows()
    source[1][key] = source[0][key]
    with pytest.raises(ValueError):
        make_folds(source)


def test_overlapping_roles_and_repeated_holdout_are_rejected():
    source = rows()
    original = make_folds(source)
    changed = copy.deepcopy(original)
    changed[0]['train'][0] = changed[0]['held_out'][0]
    with pytest.raises(ValueError):
        validate_folds(source, changed)
    changed = copy.deepcopy(original)
    changed[1] = {**copy.deepcopy(original[0]), 'fold': 1}
    with pytest.raises(ValueError):
        validate_folds(source, changed)
