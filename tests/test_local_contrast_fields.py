import numpy as np
import pytest

torch = pytest.importorskip('torch', reason='Optional photometric training')
pytestmark = pytest.mark.training


def test_local_statistics_exclude_non_skin_and_preserve_constant_regions_at_edges():
    from training.field_network import masked_local_contrasts
    photo = torch.full((1, 3, 24, 24), .35)
    mask = torch.zeros((1, 1, 24, 24))
    mask[:, :, :18, :17] = 1
    photo[:, :, 18:, :] = 100
    photo[:, :, :, 17:] = -100
    features = masked_local_contrasts(photo, mask)
    assert features.shape == (1, 12, 24, 24)
    for offset in (0, 4, 8):
        assert features[:, offset:offset + 3].abs().max() < 1e-6
        assert features[:, offset + 3].min() >= 0 and features[:, offset + 3].max() <= 1
    assert torch.equal(masked_local_contrasts(photo, torch.zeros_like(mask)), torch.zeros_like(features))


def test_local_contrast_is_offset_invariant_and_has_finite_training_gradients():
    from training.field_network import masked_local_contrasts
    torch.manual_seed(42)
    photo = torch.rand(2, 3, 24, 24, requires_grad=True)
    mask = (torch.rand(2, 1, 24, 24) > .3).float()
    first = masked_local_contrasts(photo, mask)
    shifted = masked_local_contrasts(photo + 1.5, mask)
    assert torch.allclose(first, shifted, atol=2e-6)
    first.square().mean().backward()
    assert torch.isfinite(photo.grad).all() and photo.grad.abs().max() > 0
    assert not photo.grad.expand_as(photo)[mask.expand_as(photo) == 0].any()


@pytest.mark.parametrize('module,channels', [('skin_tone', 2), ('dodge_burn', 1)])
def test_local_contrast_network_learns_bounded_maps_and_exports_nonzero_onnx(tmp_path, module, channels):
    import onnxruntime as ort
    from training.field_network import create_field_model
    from training.paired import supervised_field_loss
    torch.manual_seed(42)
    torch.set_num_threads(2)
    model = create_field_model('retouch-field-local-contrast-v4', module, width=4, limit=.5)
    inputs = torch.rand(2, 4, 64, 64) * .4 + .25
    inputs[:, 3] = 1
    inputs[:, 3, :8, :8] = 0
    target = inputs[:, :3].clone()
    target[:, 0 if module == 'skin_tone' else slice(None), 16:40, 16:40] *= .8
    assert not model(inputs).detach().any()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001)
    for _ in range(4):
        optimizer.zero_grad()
        loss = supervised_field_loss(inputs, target, model(inputs), module, .5, .001)
        loss.backward()
        assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
        optimizer.step()
    model.eval()
    with torch.inference_mode():
        expected = model(inputs[:1]).numpy()
    assert expected.shape == (1, channels, 8, 8) and 0 < abs(expected).max() <= .5
    path = tmp_path / 'model.onnx'
    torch.onnx.export(model, inputs[:1], path, input_names=['image'], output_names=['fields'],
                      opset_version=17, dynamo=False)
    session = ort.InferenceSession(str(path), providers=['CPUExecutionProvider'])
    actual = session.run(None, {'image': inputs[:1].numpy()})[0]
    np.testing.assert_allclose(actual, expected, atol=1e-6)
