import numpy as np
import pytest

from training.retouchformer_reference import output_rgb, padded_input, verify_assets, without_unused_gui_import


def test_reference_padding_and_return_preserve_native_pixels_without_resampling():
    source = np.random.default_rng(42).integers(0, 256, (384, 371, 3), dtype=np.uint8)
    padded, bounds = padded_input(source)
    encoded = padded.astype(np.float32).transpose(2, 0, 1)[None]/127.5-1
    np.testing.assert_array_equal(output_rgb(encoded, bounds), source)


@pytest.mark.parametrize('bad', ['used_import', 'alias', 'different_symbol'])
def test_reference_refuses_removing_a_used_or_unexpected_import(bad):
    sources = {'used_import': 'from turtle import st\nx = st\n',
               'alias': 'from turtle import st as other\n',
               'different_symbol': 'from turtle import up\n'}
    with pytest.raises(ValueError):
        without_unused_gui_import(sources[bad], 'st')


def test_reference_rejects_modified_source_before_import_or_checkpoint_loading(tmp_path):
    import json
    from beautystudio.model_store import digest
    source = tmp_path / 'reference.py'
    source.write_text('x=1')
    catalog = tmp_path / 'catalog.json'
    catalog.write_text(json.dumps({'assets': [{'path': source.name, 'bytes': source.stat().st_size,
                                              'sha256': digest(source)}]}))
    source.write_text('x=2')
    with pytest.raises(ValueError, match='changed'):
        verify_assets(tmp_path, catalog)


def test_reference_rejects_nonfinite_outputs_and_oversize_inputs():
    with pytest.raises(ValueError):
        output_rgb(np.full((1, 3, 512, 512), np.nan), (0, 0, 512, 512))
    with pytest.raises(ValueError):
        padded_input(np.zeros((513, 512, 3), np.uint8))


@pytest.mark.parametrize('variant', ['identity', 'red_spots', 'bright_core'])
def test_control_spots_are_reproducible_confined_and_do_not_mutate_reference(variant):
    from scripts.benchmark_retouchformer import artificial_spots
    target = np.random.default_rng(42).integers(60, 220, (192, 192, 3), dtype=np.uint8)
    original = target.copy()
    skin = np.zeros((192, 192), bool)
    skin[15:177, 15:177] = True
    source, changed = artificial_spots(target, skin, variant, 42)
    second, second_mask = artificial_spots(target, skin, variant, 42)
    np.testing.assert_array_equal(target, original)
    np.testing.assert_array_equal(source, second)
    np.testing.assert_array_equal(changed, second_mask)
    np.testing.assert_array_equal(source[~skin], target[~skin])
    np.testing.assert_array_equal(changed, np.any(source != target, axis=2))
    assert changed.any() == (variant != 'identity')


def test_asset_acquisition_refuses_an_existing_different_file_without_overwrite(tmp_path):
    import json
    from training.acquire_retouchformer import acquire
    source = tmp_path / 'reference.py'
    source.write_bytes(b'keep')
    catalog = tmp_path / 'catalog.json'
    catalog.write_text(json.dumps({'assets': [{'path': source.name, 'bytes': 4, 'sha256': '0'*64,
                                              'url': 'https://example.invalid/reference.py'}]}))
    with pytest.raises(ValueError, match='refusing overwrite'):
        acquire(tmp_path, catalog_path=catalog)
    assert source.read_bytes() == b'keep'


def test_asset_acquisition_refuses_destination_escape(tmp_path):
    import json
    from training.acquire_retouchformer import acquire
    catalog = tmp_path / 'catalog.json'
    catalog.write_text(json.dumps({'assets': [{'path': '../outside.py', 'bytes': 4, 'sha256': '0'*64,
                                              'url': 'https://example.invalid/reference.py'}]}))
    with pytest.raises(ValueError, match='location'):
        acquire(tmp_path, catalog_path=catalog)
    assert not (tmp_path.parent / 'outside.py').exists()
