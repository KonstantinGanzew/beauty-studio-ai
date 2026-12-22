import json

import numpy as np
from PIL import Image
import pytest

from beautystudio.model_store import digest
from training.annotation import AnnotationStore, export_reviewed
from training.partial_skin import export, load, prepare, seed_labels, validate_groups


def fixture(tmp_path):
    (tmp_path / 'SCIN.txt').write_text('Synthetic fixture license; no clinical image.', encoding='utf-8')
    rows, marks = [], []
    for index, split in enumerate(('train', 'validation')):
        path = tmp_path / (split+'.png')
        Image.fromarray(np.full((64, 64, 3), 100+index, np.uint8)).save(path)
        rows.append({'id': split, 'case_id': split, 'split': split, 'image': path.name,
                     'image_sha256': digest(path), 'size': 64})
        marks.append({'id': split, 'candidate_circles': [[10, 10, 2]],
                      'retain_circles': [[45, 45, 1]], 'retain_rectangles': [[20, 20, 30, 30]],
                      'note': 'Synthetic fixture only.'})
    source = tmp_path / 'source.json'
    source.write_text(json.dumps({'kind': 'partial-skin-source-pilot', 'samples': rows,
                                  'dataset': {'id': 'synthetic', 'license': 'CC0'},
                                  'license_file': 'SCIN.txt', 'license_sha256': digest(tmp_path/'SCIN.txt')}), encoding='utf-8')
    seed = tmp_path / 'seed.json'
    seed.write_text(json.dumps({'kind': 'partial-skin-seed', 'status': 'assistant-draft',
                                'expert_verified': False, 'source_manifest_sha256': digest(source),
                                'samples': marks}), encoding='utf-8')
    workspace = prepare(source, seed, tmp_path / 'review')
    return workspace, marks


def test_draft_export_and_training_require_separate_explicit_flags(tmp_path):
    workspace, marks = fixture(tmp_path)
    store = AnnotationStore(workspace)
    assert store.summary()['task'] == 'partial-skin-defects'
    assert all(store.get(key)['status'] == 'draft' and not store.get(key)['complete'] for key in store.rows)
    with pytest.raises(ValueError, match='No reviewed'):
        export(workspace, tmp_path / 'denied')
    assert not (tmp_path / 'denied').exists()
    with pytest.raises(ValueError, match='unknown pixels'):
        export_reviewed(workspace, tmp_path / 'wrong-full-mask')
    manifest = export(workspace, tmp_path / 'research', include_drafts=True)
    with pytest.raises(ValueError, match='Draft labels'):
        load(manifest)
    body, rows = load(manifest, allow_drafts=True)
    assert not body['expert_verified'] and not body['production_enabled']
    for (row, _, labels), mark in zip(rows, marks, strict=True):
        np.testing.assert_array_equal(labels, seed_labels(mark, 64))
        assert labels[10, 10] == 1 and labels[20, 20] == 0 and labels[0, 0] == 255


def test_review_does_not_convert_unknown_to_negative(tmp_path):
    workspace, _ = fixture(tmp_path)
    store = AnnotationStore(workspace)
    for identifier in store.rows:
        state = store.get(identifier)
        state.update(status='reviewed', reviewer='synthetic-test', complete=True)
        store.save(identifier, state)
    _, rows = load(export(workspace, tmp_path / 'reviewed'))
    assert all(labels[0, 0] == 255 for _, _, labels in rows)


def test_partial_split_provenance_cannot_be_reassigned(tmp_path):
    workspace, _ = fixture(tmp_path)
    body = json.loads(workspace.read_text(encoding='utf-8'))
    body['samples'][0]['source_metadata']['split'] = 'validation'
    workspace.write_text(json.dumps(body), encoding='utf-8')
    with pytest.raises(ValueError, match='metadata changed'):
        export(workspace, tmp_path / 'changed', include_drafts=True)


def test_retained_only_partial_review_is_not_a_whole_image_negative_claim(tmp_path):
    workspace, _ = fixture(tmp_path)
    store = AnnotationStore(workspace)
    state = store.get('train')
    state.update(status='reviewed', reviewer='synthetic-test', complete=True,
                 runs=[[100, 4, 2]], confirmed_negative=False)
    saved = store.save('train', state)
    assert saved['status'] == 'reviewed' and saved['confirmed_negative'] is False
    saved['confirmed_negative'] = True
    with pytest.raises(ValueError, match='whole image negative'):
        store.save('train', saved)


def test_empty_partial_review_is_rejected(tmp_path):
    workspace, _ = fixture(tmp_path)
    store = AnnotationStore(workspace)
    state = store.get('train')
    state.update(status='reviewed', reviewer='synthetic-test', complete=True, runs=[])
    with pytest.raises(ValueError, match='marked pixels'):
        store.save('train', state)


def test_test_split_is_rejected_before_missing_image_is_opened(tmp_path):
    workspace, _ = fixture(tmp_path)
    manifest = export(workspace, tmp_path / 'research', include_drafts=True)
    body = json.loads(manifest.read_text(encoding='utf-8'))
    body['samples'][0].update(split='test', image='does-not-exist.png')
    manifest.write_text(json.dumps(body), encoding='utf-8')
    with pytest.raises(ValueError, match='no reserved test'):
        load(manifest, allow_drafts=True)


@pytest.mark.parametrize('field', ['case_id', 'image_sha256'])
def test_group_leakage_is_rejected(field):
    rows = [{'id': 'a', 'split': 'train', 'case_id': 'a', 'image_sha256': 'x'},
            {'id': 'b', 'split': 'validation', 'case_id': 'b', 'image_sha256': 'y'}]
    rows[1][field] = rows[0][field]
    with pytest.raises(ValueError, match='leakage'):
        validate_groups(rows)


def test_conflicting_annotation_geometry_rejected():
    row = {'candidate_circles': [[20, 20, 3]], 'retain_circles': [], 'retain_rectangles': [[19, 19, 22, 22]]}
    with pytest.raises(ValueError, match='Conflicting'):
        seed_labels(row, 64)


def test_changed_labels_are_rejected(tmp_path):
    workspace, _ = fixture(tmp_path)
    manifest = export(workspace, tmp_path / 'research', include_drafts=True)
    (manifest.parent / 'train-labels.png').write_bytes(b'changed')
    with pytest.raises(ValueError, match='checksum'):
        load(manifest, allow_drafts=True)


def test_unknown_pixels_have_zero_loss_gradient_and_no_metric_denominator():
    torch = pytest.importorskip('torch')
    from training.train_partial_skin import balanced_loss, metrics
    labels = torch.tensor([1, 0, 255, 255])
    logits = torch.tensor([.2, -.3, 900., -900.], requires_grad=True)
    loss = balanced_loss(logits, labels)
    loss.backward()
    assert logits.grad[2:].tolist() == [0., 0.]
    torch.testing.assert_close(loss, balanced_loss(logits[:2], labels[:2]))
    stats = metrics(np.array([.6, .1, 1., 1.]), labels.numpy())
    assert stats['candidate_recall'] == 1 and stats['retained_false_positive_rate'] == 0
    assert stats['unknown_pixels'] == 2 and stats['unknown_prediction_fraction'] == 1


def test_gate_rejects_high_recall_with_collateral_selection():
    pytest.importorskip('torch')
    from training.train_partial_skin import pilot_gates
    gates = pilot_gates({'candidate_recall': .1}, {'candidate_recall': .9, 'retained_false_positive_rate': .1},
                        [{'retained_false_positive_rate': .1}],
                        {'validation_candidate_recall_min': .7, 'validation_retained_false_positive_rate_max': .02,
                         'each_validation_crop_retained_false_positive_rate_max': .05,
                         'validation_recall_gain_over_baseline_min': .05})
    assert gates['candidate_recall'] and gates['recall_improvement']
    assert not gates['retained_false_positives'] and not gates['each_crop_retained_false_positives']
