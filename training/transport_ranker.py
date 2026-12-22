"""Original neural ranking of observed skin donors; scores do not synthesize RGB."""
import torch
from torch import nn
from torch.nn import functional as F

ARCHITECTURE = "native-skin-donor-ranker-48-v1"


class DonorRanker(nn.Module):
    def __init__(self):
        super().__init__()
        layers = []
        incoming = 9
        for channels in (16, 32, 64):
            layers.extend((nn.Conv2d(incoming, channels, 3, stride=2, padding=1), nn.GroupNorm(4, channels), nn.SiLU()))
            incoming = channels
        self.encoder = nn.Sequential(*layers)
        self.score = nn.Linear(64, 1)

    def forward(self, candidates):
        features = self.encoder(candidates).mean((2, 3))
        return self.score(features).flatten()


def ranking_loss(logits, costs, lengths, temperature=1.):
    """One equally weighted soft-label choice per component, costs measured in RGB8."""
    if logits.ndim != 1 or costs.shape != logits.shape or sum(lengths) != logits.numel() or min(lengths) < 1:
        raise ValueError("Flat scores and target costs must match nonempty candidate groups.")
    if temperature <= 0:
        raise ValueError("Positive target temperature required.")
    terms, start = [], 0
    for length in lengths:
        predicted, target = logits[start:start + length], costs[start:start + length]
        distribution = F.softmax(-target.detach() / temperature, 0)
        terms.append(-(distribution * F.log_softmax(predicted, 0)).sum())
        start += length
    return torch.stack(terms).mean()
