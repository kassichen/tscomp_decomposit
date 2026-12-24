import torch.nn as nn

class Encoder(nn.Module):
    """Standard Transformer encoder over variable tokens."""
    def __init__(self, configs):
        super().__init__()
        layer = nn.TransformerEncoderLayer(
            d_model=configs.d_model, nhead=configs.n_heads,
            dim_feedforward=configs.d_ff, dropout=configs.dropout,
            activation=configs.activation, batch_first=True)
        self.encoder = nn.TransformerEncoder(layer, num_layers=configs.e_layers)

    def forward(self, x):
        # x: (B, C, d) -> (B, C, d)
        return self.encoder(x)
