import torch
import torch.nn as nn


class variable_self_attention_encoder(nn.Module):
    def __init__(self, configs):
        super().__init__()
        d_model = getattr(configs, 'd_model', None)
        if d_model is None:
            d_model = getattr(configs, 'd_ff', None)
        n_heads = getattr(configs, 'n_heads', None)
        if n_heads is None:
            n_heads = getattr(configs, 'nhead', None)
        d_ff = getattr(configs, 'd_ff', None)
        if d_ff is None:
            d_ff = 4 * d_model
        dropout = getattr(configs, 'dropout', 0.0)
        activation = getattr(configs, 'activation', 'relu')
        if not isinstance(activation, str):
            activation = 'relu'
        e_layers = getattr(configs, 'e_layers', None)
        if e_layers is None:
            e_layers = getattr(configs, 'num_layers', 1)

        self.d_model = d_model
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads,
            dim_feedforward=d_ff, dropout=dropout,
            activation=activation, batch_first=True,
            norm_first=False)
        self.encoder = nn.TransformerEncoder(layer, num_layers=e_layers)

    def forward(self, x):
        if x.dim() != 3:
            raise ValueError(
                'variable_self_attention_encoder expects input of shape (B, C, d), got %r' % (tuple(x.shape),))
        if x.size(-1) != self.d_model:
            raise ValueError(
                'variable_self_attention_encoder expects last dim == d_model (%d), got %d' % (self.d_model, x.size(-1)))
        return self.encoder(x)
