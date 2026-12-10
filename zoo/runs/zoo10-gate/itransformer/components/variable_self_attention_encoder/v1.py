import torch
import torch.nn as nn


class variable_self_attention_encoder(nn.Module):
    def __init__(self, configs):
        super().__init__()
        layer = nn.TransformerEncoderLayer(
            d_model=configs.d_model, nhead=configs.n_heads,
            dim_feedforward=configs.d_ff, dropout=configs.dropout,
            activation=configs.activation, batch_first=True)
        self.encoder = nn.TransformerEncoder(layer, num_layers=configs.e_layers)

    def forward(self, x):
        return self.encoder(x)
