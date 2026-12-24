import torch
import torch.nn as nn

class EmbeddingTokenization(nn.Module):
    """iTransformer variable tokenization: Linear(L -> d) + positional encoding."""
    def __init__(self, configs):
        super().__init__()
        self.embed = nn.Linear(configs.seq_len, configs.d_model)
        self.pos = nn.Parameter(torch.randn(1, configs.enc_in, configs.d_model) * 0.02)

    def forward(self, x):
        # x: (B, L, C)
        h = x.permute(0, 2, 1)          # (B, C, L)
        h = self.embed(h) + self.pos    # (B, C, d)
        return h
