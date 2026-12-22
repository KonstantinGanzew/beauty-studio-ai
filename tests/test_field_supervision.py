import pytest

torch = pytest.importorskip("torch", reason="Optional photometric training")
pytestmark = pytest.mark.training


@pytest.mark.parametrize("module,values", [("skin_tone", [.08, -.06]), ("dodge_burn", [.15])])
def test_inverse_gain_target_matches_renderer_and_excluded_pixels_do_not_dilute_it(module, values):
    from training.field_network import render_linear, srgb_to_linear
    from training.paired import supervised_field_loss
    source = torch.full((1, 4, 32, 32), .4)
    source[:, 3] = 1
    fields = torch.tensor(values).view(1, len(values), 1, 1).expand(1, len(values), 4, 4).clone()
    reference = render_linear(srgb_to_linear(source[:, :3]), fields, module)
    target = torch.where(reference <= .0031308, reference * 12.92, 1.055 * reference.pow(1 / 2.4) - .055)
    # Interspersed ignored pixels, including all of one coarse cell.
    source[:, 3, 0:8, 0:8] = 0
    source[:, :3, :, 3::8] = 1
    source[:, :3, :, 5::8] = 0
    loss = supervised_field_loss(source, target, fields, module, .5, 0)
    assert loss.item() < 1e-10
    wrong = supervised_field_loss(source, target, torch.zeros_like(fields), module, .5, 0)
    assert wrong.item() > .01


@pytest.mark.parametrize("module,channels", [("skin_tone", 2), ("dodge_burn", 1)])
def test_pyramid_keeps_identity_initialization_and_can_learn_nonzero_fields(module, channels):
    from training.field_network import PyramidFieldNet
    from training.paired import supervised_field_loss
    torch.manual_seed(42)
    torch.set_num_threads(2)
    model = PyramidFieldNet(module, limit=.5)
    inputs = torch.rand(3, 4, 64, 64) * .5 + .2
    inputs[:, 3] = 1
    inputs[2, 3] = 0
    target = inputs[:, :3].clone()
    target[0, 0 if module == 'skin_tone' else slice(None), 16:40, 16:40] *= .8
    fields = model(inputs)
    assert fields.shape == (3, channels, 8, 8) and not fields.detach().any()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001)
    for _ in range(3):
        optimizer.zero_grad()
        loss = supervised_field_loss(inputs, target, model(inputs), module, .5, .001)
        assert torch.isfinite(loss)
        loss.backward()
        assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
        optimizer.step()
    fields = model(inputs)
    assert fields.detach().abs().max() <= .5 and fields.detach().abs().max() > 0


def test_direct_supervision_empty_support_and_identity_have_zero_fidelity():
    from training.paired import supervised_field_loss
    inputs = torch.rand(1, 4, 32, 32)
    fields = torch.zeros(1, 2, 4, 4, requires_grad=True)
    inputs[:, 3] = 1
    assert supervised_field_loss(inputs, inputs[:, :3], fields, 'skin_tone', .2, 0).item() == 0
    inputs[:, 3] = 0
    loss = supervised_field_loss(inputs, torch.rand(1, 3, 32, 32), fields, 'skin_tone', .2, 0)
    assert loss.item() == 0
    loss.backward()
    assert not fields.grad.any()


def test_transfer_backbone_and_batchnorm_stay_frozen_when_head_learns():
    from training.transfer_fields import BlendTransferFieldNet
    from training.paired import supervised_field_loss
    torch.manual_seed(7)
    torch.set_num_threads(2)
    model = BlendTransferFieldNet('skin_tone', limit=.2).train()
    before = {name: tensor.clone() for name, tensor in model.backbone.state_dict().items()}
    assert not model.backbone.training and model.head.training
    assert all(not parameter.requires_grad for parameter in model.backbone.parameters())
    inputs = torch.rand(2, 4, 64, 64) * .5 + .2
    inputs[:, 3] = 1
    target = inputs[:, :3].clone()
    target[:, 0, 16:40, 16:40] *= .8
    fields = model(inputs)
    assert fields.shape == (2, 2, 8, 8) and not fields.detach().any()
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=.001)
    loss = supervised_field_loss(inputs, target, fields, 'skin_tone', .2, .001)
    loss.backward()
    optimizer.step()
    assert model(inputs).detach().abs().max() > 0
    assert all(torch.equal(value, before[name]) for name, value in model.backbone.state_dict().items())
