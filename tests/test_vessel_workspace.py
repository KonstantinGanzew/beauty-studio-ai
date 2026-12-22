import json

import numpy as np
from PIL import Image
import pytest

from beautystudio.model_store import digest
from training.annotation import AnnotationStore, export_reviewed
from training.vessel_annotations import load_patches, rasterize
from training.vessel_workspace import export_annotations, label_geometry, prepare


def workspace_fixture(tmp_path):
    samples, patches = [], []
    for index, split in enumerate(('train', 'val')):
        path = tmp_path / (split + '.png')
        Image.fromarray(np.full((128, 128, 3), 100 + index, np.uint8)).save(path)
        sha = digest(path)
        samples.append({'id': split, 'source_group': split, 'split': split, 'image': path.name,
                        'width': 128, 'height': 128, 'image_sha256': sha, 'original_sha256': sha})
        patches.append({'id': split, 'source_id': split, 'split': split, 'bounds': [0, 0, 128, 128],
                        'source_original_sha256': sha, 'source_image_sha256': sha,
                        'positive_strokes': [{'points': [[10, 10], [10, 20]], 'radius': 1}],
                        'negative_polygons': [[[40, 40], [45, 40], [45, 45], [40, 45]]],
                        'author': 'Synthetic fixture', 'license': 'CC0',
                        'source_page': 'https://example.invalid/fixture', 'license_url': 'https://example.invalid/terms'})
    manifest = tmp_path / 'manifest.json'
    annotations = tmp_path / 'annotations.json'
    manifest.write_text(json.dumps({'kind': 'eye-vessel-source-pilot', 'samples': samples}), encoding='utf-8')
    annotations.write_text(json.dumps({'kind': 'partial-eye-vessel-annotations', 'format_version': 1,
                                      'expert_verified': False, 'unknown_label': 255, 'negative_label': 0,
                                      'vessel_label': 1, 'patches': patches}), encoding='utf-8')
    workspace = prepare(manifest, annotations, tmp_path / 'review')
    return manifest, annotations, workspace


def test_native_pixel_conversion_preserves_holes_and_single_pixel_labels():
    labels = np.random.default_rng(42).integers(0, 3, (32, 33), dtype=np.uint8)
    positive, negative = label_geometry(labels)
    decoded = rasterize({'id': 'fixture', 'positive_strokes': positive, 'negative_polygons': negative}, labels.shape)
    expected = np.where(labels == 0, 255, np.where(labels == 1, 1, 0)).astype(np.uint8)
    np.testing.assert_array_equal(decoded, expected)


def test_workspace_drafts_require_explicit_research_export_and_roundtrip_exactly(tmp_path):
    manifest, annotations, workspace = workspace_fixture(tmp_path)
    store = AnnotationStore(workspace)
    assert store.summary()['task'] == 'partial-vessels'
    assert all(store.get(key)['status'] == 'draft' and not store.get(key)['reviewer'] for key in store.rows)
    with pytest.raises(ValueError, match='No reviewed'):
        export_annotations(workspace, tmp_path / 'not-created.json')
    assert not (tmp_path / 'not-created.json').exists()
    with pytest.raises(ValueError, match='unknown pixels'):
        export_reviewed(workspace, tmp_path / 'wrong-export')
    output = tmp_path / 'research.json'
    result = export_annotations(workspace, output, include_drafts=True)
    assert result['status'] == 'draft' and not result['expert_verified']
    before, after = load_patches(manifest, annotations), load_patches(manifest, output)
    for original, exported in zip(before, after, strict=True):
        np.testing.assert_array_equal(original.labels, exported.labels)
        np.testing.assert_array_equal(original.rgb, exported.rgb)


def test_editor_export_rejects_split_reassignment_and_frozen_source_change(tmp_path):
    _, _, workspace = workspace_fixture(tmp_path)
    original = workspace.read_text(encoding='utf-8')
    body = json.loads(original)
    body['samples'][0]['source_metadata']['split'] = 'val'
    workspace.write_text(json.dumps(body), encoding='utf-8')
    with pytest.raises(ValueError, match='metadata changed'):
        export_annotations(workspace, tmp_path / 'bad.json', include_drafts=True)
    workspace.write_text(original, encoding='utf-8')
    (workspace.parent / 'seed-annotations.json').write_text('{}', encoding='utf-8')
    with pytest.raises(ValueError, match='provenance changed'):
        export_annotations(workspace, tmp_path / 'bad.json', include_drafts=True)
