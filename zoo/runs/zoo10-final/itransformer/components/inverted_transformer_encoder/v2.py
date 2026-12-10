import torch
import torch.nn as nn


class inverted_transformer_encoder(nn.Module):
    def __init__(self, configs):
        super().__init__()
        d_model = configs.d_model
        n_heads = configs.n_heads
        if d_model % n_heads != 0:
            raise ValueError(
                "d_model (%d) must be divisible by n_heads (%d)" % (d_model, n_heads)
            )
        activation = getattr(configs, "activation", "gelu")
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=configs.d_ff,
            dropout=configs.dropout,
            activation=activation,
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=configs.e_layers)

    def forward(self, x):
        # x: (B, C, d) -- C is the number of variate tokens
        if x.dim() != 3:
            raise ValueError("expected 3D input (B, C, d), got %r" % (tuple(x.shape),))
        return self.encoder(x)
