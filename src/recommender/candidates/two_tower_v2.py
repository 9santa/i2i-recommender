import torch

from torch import nn
from torch.nn import functional as F


class MultiInterestTwoTower(nn.Module):
    """Multi-interest retrieval with trainable item embeddings."""

    def __init__(
        self,
        pretrained_embeddings: torch.Tensor,
        temperature: float = 0.1,
    ):
        super().__init__()

        dim = pretrained_embeddings.shape[1]

        self.temperature = temperature

        # ID 0 is reserved for padding and unknown items
        weights = torch.cat(
            [
                torch.zeros(size=(1, dim)),
                pretrained_embeddings.float(),
            ]
        )
