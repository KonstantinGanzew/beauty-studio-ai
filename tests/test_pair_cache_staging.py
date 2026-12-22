import json

import pytest

from training.stage_pair_cache import stage


def test_staging_verifies_shared_assets_resume_and_refuses_altered_copy(tmp_path):
    source = tmp_path / 'source'
    source.mkdir()
    for name in ('image.png', 'target.png', 'mask.png'):
        (source / name).write_bytes((name * 30).encode())
    row = {'image': 'image.png', 'target': 'target.png', 'editable_mask': 'mask.png', 'protected_mask': 'mask.png'}
    manifest = source / 'manifest.json'
    manifest.write_text(json.dumps({'format_version': 1, 'samples': [row, row]}), encoding='utf-8')
    result = stage(manifest, tmp_path / 'cache', reserve_bytes=0)
    assert result['complete'] and len(result['records']) == 4
    assert not result['test_inference_performed'] and not result['source_modified']
    assert (tmp_path / 'cache/manifest.json').read_bytes() == manifest.read_bytes()
    assert stage(manifest, tmp_path / 'cache', reserve_bytes=0)['records'] == result['records']
    (tmp_path / 'cache/image.png').write_bytes(b'changed')
    with pytest.raises(ValueError, match='refusing overwrite'):
        stage(manifest, tmp_path / 'cache', reserve_bytes=0)
    assert (source / 'image.png').read_bytes() == ('image.png' * 30).encode()


def test_staging_rejects_source_overlap_and_manifest_path_escape(tmp_path):
    manifest = tmp_path / 'manifest.json'
    manifest.write_text(json.dumps({'format_version': 1, 'samples': [{'image': '../outside.png'}]}))
    with pytest.raises(ValueError, match='separate'):
        stage(manifest, tmp_path / 'nested')
    with pytest.raises(ValueError):
        stage(manifest, tmp_path.parent / (tmp_path.name + '-cache'))
