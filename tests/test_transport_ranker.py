import pytest
import torch

from training.transport_ranker import DonorRanker, ranking_loss


def test_ranking_supervision_favours_lower_cost_and_weights_each_component_equally():
    logits = torch.zeros(5, requires_grad=True)
    costs = torch.tensor([0., 10., 9., 3., 6.])
    loss = ranking_loss(logits, costs, [2, 3])
    loss.backward()
    assert logits.grad[0] < 0 and logits.grad[1] > 0
    assert logits.grad[3] < 0 and logits.grad[2] > 0 and logits.grad[4] > 0
    assert torch.allclose(loss, (torch.log(torch.tensor(2.)) + torch.log(torch.tensor(3.))) / 2)
    with pytest.raises(ValueError):
        ranking_loss(logits, costs, [3, 3])


def test_ranker_scores_each_candidate_independently_of_batch_order():
    torch.manual_seed(21)
    model = DonorRanker().eval()
    examples = torch.rand(3, 9, 48, 48)
    with torch.inference_mode():
        values = model(examples)
        individual = torch.cat([model(row[None]) for row in examples])
        reverse = model(examples.flip(0)).flip(0)
    assert values.shape == (3,)
    assert torch.allclose(values, individual, atol=1e-6)
    assert torch.allclose(values, reverse, atol=1e-6)
