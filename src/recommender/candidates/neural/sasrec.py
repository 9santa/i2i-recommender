import torch

from torch import nn
from torch.nn import functional as F


class SASRec(nn.Module):
    """Event-aware SASRec with sparse shared item embeddings."""

    def __init__(
        self,
        pretrained_embeddings: torch.Tensor,
        hidden_dim: int = 64,
        n_heads: int = 4,
        n_layers: int = 2,
        max_len: int = 50,
        temperature: float = 0.1,
        freeze_embeddings: bool = False,
    ):
        super().__init__()

        dim = pretrained_embeddings.shape[1]

        self.temperature = temperature
        self.max_len = max_len

        # The same item matrix is used by input and ouput encoders (embedding tying)
        self.item_embedding = nn.Embedding.from_pretrained(
            pretrained_embeddings,
            freeze=freeze_embeddings,
            sparse=True,
            padding_idx=0,
        )

        self.event_embedding = nn.Embedding(
            num_embeddings=4,
            embedding_dim=8,
            padding_idx=0,
        )

        self.position_embedding = nn.Embedding(
            max_len,
            hidden_dim,
        )

        self.input_projection = nn.Linear(
            dim + 8 + 1,
            hidden_dim,
        )

        self.input_norm = nn.LayerNorm(hidden_dim)

        self.dropout = nn.Dropout(0.1)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=n_heads,
            dim_feedforward=hidden_dim * 4,
            dropout=0.1,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )

        self.encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=n_layers,
            enable_nested_tensor=False,
        )

        self.output_projection = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, dim),
        )

        # Anchor finetuning is used during contact fune-tuning
        self.anchor_projection = nn.Linear(
            dim,
            dim,
            bias=False,
        )
        nn.init.zeros_(self.anchor_projection.weight)

        # Initially preserve pretrained collaborative ALS similarity
        nn.init.normal_(
            self.output_projection[-1].weight,
            std=0.005,
        )

        nn.init.zeros_(self.output_projection[-1].bias)

    def encode_ids(self, ids: torch.Tensor):
        return F.normalize(
            self.item_embedding(ids.long()),
            dim=-1,
            eps=1e-6,
        )

    def encode_states(
        self,
        ids: torch.Tensor,
        events: torch.Tensor,
        gaps: torch.Tensor,
    ):
        """Compute a causal representation for every position."""

        mask = ids != 0

        item_vectors = self.encode_ids(ids)

        event_vectors = self.event_embedding(events.long())

        x = torch.cat(
            [
                item_vectors,
                event_vectors,
                gaps.float().unsqueeze(-1),
            ],
            dim=-1,
        )

        positions = torch.arange(
            x.shape[1],
            device=x.device,
        )

        x = self.input_projection(x)

        x = self.input_norm(x + self.position_embedding(positions))

        x = self.dropout(x)

        # True values in this mask forbid attention
        causal_mask = torch.triu(
            torch.ones(
                (x.shape[1], x.shape[1]),
                dtype=torch.bool,
                device=x.device,
            ),
            diagonal=1,
        )

        contextual = self.encoder(
            x,
            mask=causal_mask,
            src_key_padding_mask=~mask,
        )

        states = F.normalize(
            item_vectors + self.output_projection(contextual),
            dim=-1,
            eps=1e-6,
        )

        return states

    def encode_query(self, batch):
        """Encode the final user state for contact retrieval."""

        ids = batch["ids"]

        states = self.encode_states(
            ids,
            batch["events"],
            batch["gaps"],
        )

        lengths = (ids != 0).sum(dim=1)

        last_positions = (lengths - 1).clamp_min(0)

        rows = torch.arange(
            len(ids),
            device=ids.device,
        )

        query = states[rows, last_positions]

        anchor = self.encode_ids(batch["anchor_ids"])

        query = F.normalize(
            query + self.anchor_projection(anchor),
            dim=-1,
            eps=1e-6,
        )

        # Adapt SASRec to the existing multi-vector retriever
        return (
            query.unsqueeze(1),
            lengths.gt(0).unsqueeze(1),
            query.new_zeros((len(query), 1)),
        )

    def encode_item(self, batch):
        vectors = self.encode_ids(batch["ids"])

        bias = vectors.new_zeros(vectors.shape[:-1])

        return vectors, bias

    @staticmethod
    def score_shared(
        interests,
        interest_mask,
        interest_bias,
        item_vectors,
        item_bias,
    ):
        """Dot product with a shared set of candidate embeddings."""

        scores = interests[:, 0] @ item_vectors.T

        return scores.masked_fill(
            ~interest_mask[:, :1],
            float("-inf"),
        )

    def add_repeat_scores(
        self,
        scores,
        query_batch,
        raw_ids,
        repeat_weight: float = 0.0,
    ):
        # No handcrafted repeat prior in this source.
        return scores
