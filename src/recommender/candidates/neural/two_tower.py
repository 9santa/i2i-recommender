import torch
from torch import nn
from torch.nn import functional as F

from .data import (
    ITEM_NUM_DIM,
    META_BUCKETS,
    QUERY_NUM_DIM,
)


class SharedEmbeddings(nn.Module):
    """Shared item ID and metadata representations."""

    def __init__(
        self,
        pretrained_embeddings: torch.Tensor,
        cat_dim: int = 8,
        id_dropout: float = 0.1,
        freeze_item_embeddings: bool = True,
    ):
        super().__init__()

        self.dim = pretrained_embeddings.shape[1]
        self.cat_dim = cat_dim
        self.id_dropout = id_dropout

        self.item = nn.Embedding.from_pretrained(
            pretrained_embeddings,
            freeze=freeze_item_embeddings,
            padding_idx=0,
            sparse=True,
        )

        self.metadata = nn.ModuleList(
            [
                nn.Embedding(
                    num_embeddings=buckets + 1,
                    embedding_dim=cat_dim,
                    padding_idx=0,
                )
                for buckets in META_BUCKETS
            ]
        )

    def encode_ids(self, ids: torch.Tensor):
        ids = ids.long()

        if self.training and self.id_dropout > 0:
            dropped = (
                torch.rand(
                    ids.shape,
                    device=ids.device,
                )
                < self.id_dropout
            )

            ids = ids.masked_fill(dropped, 0)

        return F.normalize(
            self.item(ids),
            dim=-1,
            eps=1e-6,
        )

    def encode_metadata(self, cats: torch.Tensor):
        cats = cats.long()

        embeddings = [
            embedding(cats[..., i]) for i, embedding in enumerate(self.metadata)
        ]

        return torch.cat(
            embeddings,
            dim=-1,
        )


class QueryTower(nn.Module):
    """Transformer-based multi-interest sequnce encoder."""

    def __init__(
        self,
        dim: int = 32,
        cat_dim: int = 8,
        hidden_dim: int = 64,
        event_dim: int = 8,
        n_heads: int = 4,
        n_layers: int = 2,
        n_interests: int = 4,
        max_seq_len: int = 20,
    ):
        super().__init__()

        self.n_interests = n_interests

        self.event_embedding = nn.Embedding(
            num_embeddings=4,
            embedding_dim=event_dim,
            padding_idx=0,
        )

        self.position_embedding = nn.Embedding(
            max_seq_len,
            hidden_dim,
        )

        input_dim = dim + len(META_BUCKETS) * cat_dim + event_dim + QUERY_NUM_DIM

        self.input_projection = nn.Linear(
            input_dim,
            hidden_dim,
        )

        self.input_norm = nn.LayerNorm(hidden_dim)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=n_heads,
            dim_feedforward=hidden_dim * 2,
            dropout=0.1,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )

        self.encoder = nn.TransformerEncoder(
            encoder_layer=encoder_layer,
            num_layers=n_layers,
            enable_nested_tensor=False,
        )

        # Produce multiple attention distributions
        # over the same contextualized sequence
        self.interest_attention = nn.Linear(
            hidden_dim,
            n_interests,
        )

        self.interest_projecion = nn.Linear(
            hidden_dim,
            dim,
        )

        self.local_projection = nn.Linear(
            hidden_dim,
            dim,
        )

        self.local_bias = nn.Linear(
            hidden_dim,
            1,
        )

        # Start near the pretrained item representation
        nn.init.normal_(
            self.interest_projecion.weight,
            std=0.005,
        )

        nn.init.zeros_(self.interest_projecion.bias)

        nn.init.normal_(
            self.local_projection.weight,
            std=0.005,
        )

        nn.init.zeros_(self.local_projection.bias)

        nn.init.zeros_(self.local_bias.weight)

        nn.init.zeros_(self.local_bias.bias)

    def forward(
        self,
        batch,
        shared: SharedEmbeddings,
    ):
        mask = batch["mask"].bool()

        item_vectors = shared.encode_ids(batch["ids"])
        meta_vectors = shared.encode_metadata(batch["cats"])
        event_vectors = self.event_embedding(batch["events"].long())
        numbers = batch["numbers"].float()

        x = torch.cat(
            [
                item_vectors,
                meta_vectors,
                event_vectors,
                numbers,
            ],
            dim=-1,
        )

        x = self.input_projection(x)

        positions = torch.arange(
            x.shape[1],
            device=x.device,
        )

        x = self.input_norm(x + self.position_embedding(positions))

        # Padded tokens do not participate in attention
        contextual = self.encoder(
            x,
            src_key_padding_mask=~mask,
        )

        # Shape: [B, K, L]
        attention_logits = self.interest_attention(contextual).transpose(1, 2)

        attention_logits = attention_logits.masked_fill(
            ~mask[:, None, :],
            float(
                "-inf",
            ),
        )

        attention = F.softmax(
            attention_logits,
            dim=-1,
        )

        # Extract K learned interest representations
        pooled_context = torch.bmm(
            attention,
            contextual,
        )

        pooled_items = torch.bmm(
            attention,
            item_vectors,
        )

        global_interests = F.normalize(
            pooled_items + self.interest_projecion(pooled_context),
            dim=-1,
            eps=1e-6,
        )

        local_interests = F.normalize(
            item_vectors + self.local_projection(contextual),
            dim=-1,
            eps=1e-6,
        )

        interests = torch.cat(
            [
                global_interests,
                local_interests,
            ],
            dim=1,
        )

        global_mask = torch.ones(
            (
                contextual.shape[0],
                self.n_interests,
            ),
            dtype=torch.bool,
            device=contextual.device,
        )

        interest_mask = torch.cat(
            [
                global_mask,
                mask,
            ],
            dim=1,
        )

        # A configurable initial preference for recent interactions
        recency_prior = -0.02 * numbers[..., 0]
        favorite_prior = 0.03 * numbers[..., 2]

        # Preserve the initial local-intereset priot,
        # but constrain the trainable correction.
        learned_bias = 0.1 + 0.1 * torch.tanh(self.local_bias(contextual).squeeze(-1))

        local_bias = recency_prior + favorite_prior + learned_bias

        global_bias = torch.zeros(
            (
                contextual.shape[0],
                self.n_interests,
            ),
            device=contextual.device,
        )

        interest_bias = torch.cat(
            [
                global_bias,
                local_bias,
            ],
            dim=1,
        )

        return (
            interests,
            interest_mask,
            interest_bias,
        )


class ItemTower(nn.Module):
    """Encode item identity, metadata and popularity features."""

    def __init__(
        self,
        dim: int = 32,
        cat_dim: int = 8,
    ):
        super().__init__()

        input_dim = dim + len(META_BUCKETS) * cat_dim + ITEM_NUM_DIM

        self.mlp = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(128, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Linear(64, dim),
        )

        # Candidate-specific popularity/activity prior.
        self.item_bias = nn.Sequential(
            nn.Linear(ITEM_NUM_DIM, 32),
            nn.GELU(),
            nn.Linear(32, 1),
        )

        nn.init.normal_(
            self.mlp[-1].weight,
            std=0.005,
        )

        nn.init.zeros_(self.mlp[-1].bias)

        nn.init.zeros_(self.item_bias[-1].weight)

        nn.init.zeros_(self.item_bias[-1].bias)

    def forward(
        self,
        batch,
        shared: SharedEmbeddings,
    ):
        id_vectors = shared.encode_ids(batch["ids"])

        meta_vectors = shared.encode_metadata(batch["cats"])

        numbers = batch["numbers"].float()

        x = torch.cat(
            [
                id_vectors,
                meta_vectors,
                numbers,
            ],
            dim=-1,
        )

        # Residual preserves collaborative representations,
        # while the MLP learns task-specific side information.
        embeddings = F.normalize(
            id_vectors + self.mlp(x),
            dim=-1,
            eps=1e-6,
        )

        bias = 0.1 * torch.tanh(self.item_bias(numbers).squeeze(-1))

        return embeddings, bias


class MultiInterestTwoTower(nn.Module):
    """End-to-end multi-interest Two-Tower."""

    def __init__(
        self,
        pretrained_embeddings: torch.Tensor,
        temperature: float = 0.1,
        freeze_item_embeddings: bool = True,
        id_dropout: float = 0.1,
    ):
        super().__init__()

        dim = pretrained_embeddings.shape[1]

        self.temperature = temperature

        self.shared = SharedEmbeddings(
            pretrained_embeddings=pretrained_embeddings,
            freeze_item_embeddings=freeze_item_embeddings,
            id_dropout=id_dropout,
        )

        self.query_tower = QueryTower(
            dim=dim,
        )

        self.item_tower = ItemTower(
            dim=dim,
        )

        self.repeat_mlp = nn.Sequential(
            nn.Linear(3, 32),
            nn.Tanh(),
            nn.Linear(32, 1),
        )

        # Start with the predefined repeat prior.
        nn.init.zeros_(self.repeat_mlp[-1].weight)
        nn.init.zeros_(self.repeat_mlp[-1].bias)

    def add_repeat_scores(
        self, scores, query_batch, raw_ids, repeat_weight: float = 1.0
    ):
        """Apply the same sparse exact-ID term before either loss or retrieval top-k."""
        history = query_batch["history_ids"]
        candidates = raw_ids.to(history.dtype).expand_as(scores).contiguous()
        slots = torch.searchsorted(history.contiguous(), candidates).clamp_max(
            history.shape[1] - 1
        )
        matched = (history.gather(1, slots) == candidates) & (candidates < 2**31)
        rows, cols = matched.nonzero(as_tuple=True)
        features = query_batch["history_features"][rows, slots[rows, cols]]
        # The prior is expressed in training-logit units.
        prior = 4 - features[:, 0] + features[:, 1] + features[:, 2]
        scores[rows, cols] += (
            repeat_weight
            * self.temperature
            * (prior + self.repeat_mlp(features).flatten())
        )
        return scores

    def encode_query(self, batch):
        return self.query_tower(
            batch,
            self.shared,
        )

    def encode_item(self, batch):
        return self.item_tower(
            batch,
            self.shared,
        )

    @staticmethod
    def score_sampled(
        interests,
        interest_mask,
        interest_bias,
        item_vectors,
        item_bias,
    ):
        """Score separate candidate sets for each request."""

        # [B, K, D] x [B, N, D] -> [B, K, N]
        scores = torch.einsum(
            "bkd,bnd->bkn",
            interests,
            item_vectors,
        )

        scores = scores + interest_bias.unsqueeze(-1)

        scores = scores.masked_fill(
            ~interest_mask.unsqueeze(-1),
            float("-inf"),
        )

        return scores.max(dim=1).values + item_bias

    @staticmethod
    def score_shared(
        interests,
        interest_mask,
        interest_bias,
        item_vectors,
        item_bias,
    ):
        """Score one shared candidate set against multiple requests."""

        # [B, K, D] x [N, D] -> [B, K, N]
        scores = torch.einsum(
            "bkd,nd->bkn",
            interests,
            item_vectors,
        )

        scores = scores + interest_bias.unsqueeze(-1)

        scores = scores.masked_fill(
            ~interest_mask.unsqueeze(-1),
            float("-inf"),
        )

        return scores.max(dim=1).values + item_bias.unsqueeze(0)
