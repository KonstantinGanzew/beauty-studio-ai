import json
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest

from beautystudio.model_store import digest
from training.vessel_annotations import load_patches, rasterize


def annotation():
    return {'id': 'patch', 'positive_strokes': [{'points': [[10, 10], [10, 20]], 'radius': 1}],
            'negative_polygons': [[[30, 30], [40, 30], [40, 40], [30, 40]]]}


def test_partial_raster_keeps_unknown_and_rejects_conflicting_labels():
    row = annotation()
    labels = rasterize(row, (128, 128))
    assert labels[15, 10] == 1 and labels[35, 35] == 0 and labels[100, 100] == 255
    row['positive_strokes'][0]['points'] = [[35, 35]]
    with pytest.raises(ValueError, match='conflict'):
        rasterize(row, (128, 128))


@pytest.mark.parametrize('point', [[128, 0], [-1, 0], [1.5, 0], [True, 0]])
def test_partial_annotations_reject_out_of_bounds_and_noninteger_coordinates(point):
    row = annotation()
    row['positive_strokes'][0]['points'] = [point]
    with pytest.raises(ValueError, match='coordinate'):
        rasterize(row, (128, 128))


def source_fixture(tmp_path):
    samples, patches = [], []
    for i, split in enumerate(('train', 'val', 'reserved')):
        path = tmp_path / f'{split}.png'
        Image.fromarray(np.full((128, 128, 3), 100 + i, np.uint8)).save(path)
        sha = digest(path)
        samples.append({'id': split, 'source_group': split, 'split': split, 'image': path.name,
                        'width': 128, 'height': 128, 'image_sha256': sha, 'original_sha256': sha})
        if split != 'reserved':
            patches.append({**annotation(), 'id': split, 'source_id': split, 'split': split,
                            'source_original_sha256': sha, 'source_image_sha256': sha, 'bounds': [0, 0, 128, 128]})
    manifest = {'kind': 'eye-vessel-source-pilot', 'samples': samples}
    annotations = {'kind': 'partial-eye-vessel-annotations', 'format_version': 1, 'expert_verified': False,
                   'unknown_label': 255, 'negative_label': 0, 'vessel_label': 1, 'patches': patches}
    manifest_path, annotation_path = tmp_path / 'manifest.json', tmp_path / 'annotations.json'
    manifest_path.write_text(json.dumps(manifest), encoding='utf-8')
    annotation_path.write_text(json.dumps(annotations), encoding='utf-8')
    return manifest_path, annotation_path, manifest, annotations


def test_loader_does_not_read_reserved_image_and_rejects_cross_split_duplicates(tmp_path):
    manifest_path, annotation_path, manifest, _ = source_fixture(tmp_path)
    (tmp_path / 'reserved.png').unlink()
    assert len(load_patches(manifest_path, annotation_path)) == 2
    manifest['samples'][1]['image_sha256'] = manifest['samples'][0]['image_sha256']
    manifest_path.write_text(json.dumps(manifest), encoding='utf-8')
    with pytest.raises(ValueError, match='crosses'):
        load_patches(manifest_path, annotation_path)


def test_loader_rejects_reserved_annotation_and_modified_source(tmp_path):
    manifest_path, annotation_path, _, annotations = source_fixture(tmp_path)
    original = json.dumps(annotations)
    annotations['patches'][1]['source_id'] = 'reserved'
    annotation_path.write_text(json.dumps(annotations), encoding='utf-8')
    with pytest.raises(ValueError, match='reserved'):
        load_patches(manifest_path, annotation_path)
    annotation_path.write_text(original, encoding='utf-8')
    (tmp_path / 'val.png').write_bytes(b'changed source')
    with pytest.raises(ValueError, match='checksum'):
        load_patches(manifest_path, annotation_path)


def test_partial_loss_unknown_pixels_have_exactly_zero_gradient():
    torch = pytest.importorskip('torch')
    from training.vessel_network import partial_loss
    logits = torch.zeros((1, 1, 2, 3), requires_grad=True)
    labels = torch.tensor([[[1, 0, 255], [255, 0, 255]]])
    loss = partial_loss(logits, labels)
    loss.backward()
    assert logits.grad[0, 0, 0, 0] < 0 and logits.grad[0, 0, 0, 1] > 0
    assert torch.count_nonzero(logits.grad[:, 0][labels == 255]) == 0
    with pytest.raises(ValueError, match='unlabelled'):
        partial_loss(logits, torch.full_like(labels, 255))


def test_native_augmentation_preserves_spatial_alignment_and_unknowns():
    pytest.importorskip('torch')
    from training.vessel_network import training_crop, padded_tensor
    labels = np.full((128, 128), 255, np.uint8)
    labels[10:30, 15:40], labels[65:100, 80:110] = 1, 0
    rgb = np.zeros((128, 128, 3), np.uint8)
    rgb[labels == 1, 0], rgb[labels == 0, 1] = 255, 255
    patch = SimpleNamespace(rgb=rgb, labels=labels)
    for seed in range(12):
        image, target = training_crop(patch, np.random.default_rng(seed))
        assert image.dtype == np.float32 and image.shape == (3, 128, 128)
        assert (image[0][target == 1] > .5).all() and (image[1][target == 0] > .5).all()
        assert np.count_nonzero(target == 255) == np.count_nonzero(labels == 255)
    tensor = padded_tensor(rgb)
    np.testing.assert_array_equal(tensor[0, :, :128, :128], (rgb.astype(np.float32) / 127.5 - 1).transpose(2, 0, 1))


def test_partial_metrics_do_not_count_unknown_predictions_as_true_or_false():
    pytest.importorskip('torch')
    from training.train_vessels import counts, metrics
    labels = np.array([[1, 0, 255, 255]], np.uint8)
    row = counts(np.ones(labels.shape), labels, .5)
    result = metrics([row])
    assert result['tp'] == result['fp'] == 1 and result['selected_unknown'] == 2
    assert result['precision_on_labelled_pixels'] == .5


def test_working_conversion_strips_source_metadata_and_preserves_rgb_pixels():
    from io import BytesIO
    from training.acquire_eye_vessels import working_png
    image = Image.fromarray(np.full((32, 40, 3), [105, 75, 120], np.uint8))
    exif = Image.Exif()
    exif[270] = 'Source metadata must not enter the working PNG'
    payload = BytesIO()
    image.save(payload, format='PNG', exif=exif)
    with Image.open(BytesIO(working_png(payload.getvalue()))) as actual:
        assert not actual.getexif() and not actual.info
        np.testing.assert_array_equal(np.array(actual), np.array(image))


def test_vessel_runtime_rejects_bad_tensor_and_invalid_probabilities():
    from training.vessel_candidate import VesselCandidate
    model = object.__new__(VesselCandidate)
    image = np.zeros((1, 3, 256, 256), np.float32)
    output = np.full((1, 1, 256, 256), .5, np.float32)
    model.session = SimpleNamespace(run=lambda *args: [output])
    np.testing.assert_array_equal(model.predict_tensor(image), output)
    with pytest.raises(ValueError, match='finite'):
        model.predict_tensor(image + 2)
    output[0, 0, 0, 0] = np.nan
    with pytest.raises(ValueError, match='probabilities'):
        model.predict_tensor(image)
