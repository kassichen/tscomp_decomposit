import torch
import torch.nn as nn


class transformer_encoder(nn.Module):
    def __init__(self, configs):
        super().__init__()
        d_model = configs.d_model
        n_heads = configs.n_heads
        if d_model % n_heads != 0:
            raise ValueError(
                "d_model (%d) must be divisible by n_heads (%d)" % (d_model, n_heads)
            )
        self.d_model = d_model
        self.n_heads = n_heads

        activation = getattr(configs, "activation", "gelu")
        if isinstance(activation, str):
            act = activation.lower()
            if act in ("gelu", "relu"):
                activation = act
            else:
                raise ValueError("Unsupported activation: %r" % (activation,))

        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=configs.d_ff,
            dropout=configs.dropout,
            activation=activation,
            batch_first=True,
            norm_first=False,
            bias=True,
        )
        self.encoder = nn.TransformerEncoder(
            layer, num_layers=configs.e_layers, enable_nested_tensor=False
        )

    def forward(self, x):
        if x.dim() != 3:
            raise ValueError(
                "transformer_encoder expects input of shape (B, L, d), got %r"
                % (tuple(x.shape),)
            )
        if x.shape[-1] != self.d_model:
            raise ValueError(
                "transformer_encoder expects last dim == d_model (%d), got %d"
                % (self.d_model, x.shape[-1])
            )
        return self.encoder(x)
