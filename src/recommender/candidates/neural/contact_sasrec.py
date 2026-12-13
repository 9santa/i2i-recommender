"""Causal SASRec for 24-hour contacts, with a different frozen ALS basis per day."""

import numpy as np
import torch
from torch import nn

from recommender.candidates.tiny_two_tower import lookup_vectors
from recommender.validation import HOUR_US

from .catalog_training import CatalogTwoTower
from .sequential_data import CONTEXT_KEYS, build_sequences

MAX_LEN = 50
# Last four channels of each token are event, gap, age, anchor match.
N_EXTRA = 4


def sequence_inputs(history, requests, factors, cutoff):
    """Right-pad events, retaining repeated actions and items absent from ALS."""
    sequences = build_sequences(history, cutoff, max_len=MAX_LEN, contexts=requests)
    aligned = requests.select(*CONTEXT_KEYS, "anchor_item_id").join(
        sequences, on=CONTEXT_KEYS, how="left", maintain_order="left"
    )
    dim = factors.item_factors.shape[1]
    result = np.zeros((requests.height, MAX_LEN, dim + N_EXTRA), np.float32)
    for row, (anchor, items, events, times) in enumerate(
        aligned.select("anchor_item_id", "items", "events", "times").iter_rows()
    ):
        if not items:
            continue
        ids = np.asarray(items)
        times = np.asarray(times, dtype=np.int64)
        tokens = result[row, : len(items)]
        tokens[:, :dim], _ = lookup_vectors(ids, factors)
        tokens[:, dim] = np.where(np.asarray(events) == 0, 4, events)
        tokens[:, dim + 1] = np.log1p(np.diff(times, prepend=times[0]) / HOUR_US)
        tokens[:, dim + 2] = np.log1p((cutoff - times) / HOUR_US)
        tokens[:, dim + 3] = ids == anchor
    return result


class ContactSASRec(CatalogTwoTower):
    """Causal hidden states reweight historical items in the current ALS space."""

    def __init__(self, hidden=64):
        super().__init__()
        self.events = nn.Embedding(5, 8, padding_idx=0)
        self.positions = nn.Embedding(MAX_LEN, hidden)
        self.project = nn.Linear(MAX_LEN + 8 + 4, hidden)
        self.encoder = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                hidden,
                4,
                4 * hidden,
                batch_first=True,
                norm_first=True,
                activation="gelu",
            ),
            2,
            norm=nn.LayerNorm(hidden),
            enable_nested_tensor=False,
        )
        self.readout = nn.Linear(hidden, MAX_LEN)
        nn.init.zeros_(self.readout.weight)
        nn.init.zeros_(self.readout.bias)
        self.register_buffer(
            "future", torch.ones(MAX_LEN, MAX_LEN, dtype=torch.bool).triu(1)
        )

    def encode_sequence(self, inputs, tokens):
        anchor, history = inputs.chunk(2, dim=-1)
        vectors, event, context = tokens.split([anchor.shape[1], 1, 3], dim=-1)
        event = event.squeeze(-1).long()
        valid = event != 0
        # Absolute ALS coordinates from different days are incomparable.
        # Only pass inner products and scalar features into trainable layers.
        gram = (vectors @ vectors.transpose(1, 2)).masked_fill(self.future, 0)
        similarity = (vectors * anchor[:, None]).sum(-1, keepdim=True)
        features = torch.cat([gram, self.events(event), context, similarity], dim=-1)
        x = self.project(features) + self.positions.weight
        padding = ~valid
        padding[:, 0] = False  # Avoid fully masked attention for empty histories.
        states = self.encoder(x, mask=self.future, src_key_padding_mask=padding)
        last = (valid.sum(1) - 1).clamp_min(0)
        logits = self.readout(states[torch.arange(len(x), device=x.device), last])
        weights = logits.tanh() * valid
        weights = weights / valid.sum(1, keepdim=True).clamp_min(1).sqrt()
        delta = (weights.unsqueeze(-1) * vectors).sum(1)
        # Exact CatalogTwoTower initialization, then learn a sequential residual.
        return super().encode_query(torch.cat([anchor, history + delta], dim=1))
