import torch
import torch.nn as nn


class EmbeddingTokenizationComponent(nn.Module):
    """Inverted embedding: each variate's complete time series is one token."""

    def __init__(self, configs):
        super().__init__()
        self.seq_len = configs.seq_len
        self.d_model = configs.d_model
        self.dropout_prob = configs.dropout

        # The original DataEmbedding_inverted is constructed with c_in=seq_len.
        # When x_mark is supplied, values and marks are concatenated along the
        # variate/token channel dimension before this projection.
        self.value_embedding = nn.Linear(configs.seq_len, configs.d_model)
        self.dropout = nn.Dropout(p=configs.dropout)

    def forward(self, x_enc, x_mark_enc=None):
        if x_enc.ndim != 3:
            raise ValueError(f"x_enc must have shape [B, L, N], got {tuple(x_enc.shape)}")

        x = x_enc.permute(0, 2, 1)

        if x_mark_enc is not None:
            if x_mark_enc.ndim != 3:
                raise ValueError(
                    "x_mark_enc must have shape [B, L, M] before inversion, "
                    f"got {tuple(x_mark_enc.shape)}"
                )
            x_mark = x_mark_enc.permute(0, 2, 1)
            if x_mark.shape[-1] != self.seq_len:
                raise ValueError(
                    "x_mark_enc time length must equal seq_len, "
                    f"got {x_mark.shape[-1]} and expected {self.seq_len}"
                )
            x = torch.cat([x, x_mark], dim=1)

        if x.shape[-1] != self.value_embedding.in_features:
            raise ValueError(
                "Inverted embedding width mismatch: concatenated variate/mark "
                f"channels produce {x.shape[-1]}, but the original projection "
                f"expects {self.value_embedding.in_features}. With N variates "
                "and M mark channels, the source implementation requires N + M = seq_len."
            )

        x = self.value_embedding(x)
        return self.dropout(x)
