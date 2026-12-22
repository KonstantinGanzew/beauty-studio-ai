"""Case-held-out development folds; no claim of independent identities or expert labels."""
import numpy as np


def make_folds(rows, seed=20261222):
    if len(rows) != 20 or len({row['id'] for row in rows}) != 20:
        raise ValueError('This bounded protocol requires twenty unique crop IDs.')
    for key in ('case_id', 'source_image_sha256'):
        if len({row[key] for row in rows}) != 20:
            raise ValueError('One unique source case and image per crop is required.')
    if any(type(row['candidate_pixels']) is not int or row['candidate_pixels'] < 0
           or type(row['retained_pixels']) is not int or row['retained_pixels'] <= 0 for row in rows):
        raise ValueError('Valid known-label counts are required.')
    positive = sorted(row['id'] for row in rows if row['candidate_pixels'])
    negative = sorted(row['id'] for row in rows if not row['candidate_pixels'])
    if (len(positive), len(negative)) != (14, 6):
        raise ValueError('Expected fourteen cases with candidates and six with retained labels only.')
    rng = np.random.default_rng(seed)
    positive = list(rng.permutation(positive))
    negative = list(rng.permutation(negative))
    all_ids = {row['id'] for row in rows}
    folds = []
    p, n = 0, 0
    for index, positive_count in enumerate((3, 3, 3, 3, 2)):
        negative_count = 4 - positive_count
        held_out = sorted(positive[p:p + positive_count] + negative[n:n + negative_count])
        p, n = p + positive_count, n + negative_count
        remaining_positive = sorted(set(positive) - set(held_out))
        remaining_negative = sorted(set(negative) - set(held_out))
        inner_rng = np.random.default_rng(seed + index + 1)
        validation = sorted(list(inner_rng.permutation(remaining_positive)[:2])
                            + list(inner_rng.permutation(remaining_negative)[:1]))
        train = sorted(all_ids - set(held_out) - set(validation))
        folds.append({'fold': index, 'train': train, 'validation': validation, 'held_out': held_out})
    validate_folds(rows, folds)
    return folds


def validate_folds(rows, folds):
    by_id = {row['id']: row for row in rows}
    if len(by_id) != 20 or len(folds) != 5:
        raise ValueError('Expected five folds over twenty source cases.')
    outer = []
    for index, fold in enumerate(folds):
        if fold['fold'] != index:
            raise ValueError('Fold numbering changed.')
        groups = [fold[key] for key in ('train', 'validation', 'held_out')]
        if [len(group) for group in groups] != [13, 3, 4]:
            raise ValueError('Expected 13 train, 3 inner validation and 4 held-out cases.')
        flat = [identifier for group in groups for identifier in group]
        if len(set(flat)) != 20 or set(flat) != set(by_id):
            raise ValueError('Duplicate, missing or overlapping fold roles.')
        for key in ('case_id', 'source_image_sha256'):
            sets = [{by_id[name][key] for name in group} for group in groups]
            if any(sets[i] & sets[j] for i in range(3) for j in range(i)):
                raise ValueError('A source case or image leaks between fold roles.')
        for group in groups:
            if not sum(by_id[name]['candidate_pixels'] for name in group):
                raise ValueError('Each role must contain known positive pixels.')
        outer.extend(fold['held_out'])
    if len(outer) != 20 or set(outer) != set(by_id):
        raise ValueError('Every case must be held out exactly once.')
