import numpy as np
import pytest

torch = pytest.importorskip('torch')

from training.vessel_contrast import ContrastVesselNet, contrast_features, patch_hard_loss  # noqa: E402


def test_local_features_preserve_raw_input_and_ignore_constant_color_offset():
    torch.manual_seed(19)
    image = torch.rand(1, 3, 32, 40) * .5
    before = image.clone()
    actual = contrast_features(image)
    torch.testing.assert_close(actual[:, :3], image, atol=0, rtol=0)
    shifted = contrast_features(image + torch.tensor([.1, -.2, .3])[None, :, None, None])
    torch.testing.assert_close(actual[:, 3:], shifted[:, 3:], atol=2e-6, rtol=0)
    torch.testing.assert_close(image, before, atol=0, rtol=0)
    uniform = contrast_features(torch.full_like(image, .25))
    assert torch.count_nonzero(uniform[:, 3:]) == 0


def test_hard_loss_mines_only_explicit_negatives_and_balances_crops():
    logits = torch.tensor([[[[0., -3., 2., 10.]]], [[[0., 0., 0., 0.]]]], requires_grad=True)
    labels = torch.tensor([[[1, 0, 0, 255]], [[0, 0, 0, 0]]])
    actual = patch_hard_loss(logits, labels, fraction=.5)
    expected = ((torch.nn.functional.softplus(torch.tensor(0.)) + torch.nn.functional.softplus(torch.tensor(2.))) / 2
                + torch.nn.functional.softplus(torch.tensor(0.))) / 2
    torch.testing.assert_close(actual, expected)
    actual.backward()
    assert logits.grad[0, 0, 0, 3] == 0 and logits.grad[0, 0, 0, 1] == 0
    assert logits.grad[0, 0, 0, 2] > 0 and logits.grad[0, 0, 0, 0] < 0
    with pytest.raises(ValueError, match='unlabelled'):
        patch_hard_loss(logits, torch.full_like(labels, 255))


def test_contrast_network_learns_line_selection_without_smoothing_rgb():
    torch.set_num_threads(2)
    torch.manual_seed(42)
    image = torch.full((2, 3, 32, 32), .5)
    image[:, 1:, :, 15:18] -= .15
    labels = torch.zeros((2, 32, 32), dtype=torch.uint8)
    labels[:, :, 15:18] = 1
    original = image.clone()
    model = ContrastVesselNet()
    optimizer = torch.optim.Adam(model.parameters(), lr=.005)
    initial = float(patch_hard_loss(model(image), labels).detach())
    for _ in range(30):
        optimizer.zero_grad()
        loss = patch_hard_loss(model(image), labels)
        loss.backward()
        optimizer.step()
    assert float(loss.detach()) < initial * .4
    np.testing.assert_array_equal(image.numpy(), original.numpy())
