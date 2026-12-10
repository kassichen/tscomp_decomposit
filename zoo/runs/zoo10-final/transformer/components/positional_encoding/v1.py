import torch
import torch.nn as nn


class positional_encoding(nn.Module):
    def __init__(self, configs):
        super().__init__()
        self.pos = nn.Parameter(torch.randn(1, configs.seq_len, configs.d_model) * 0.02)

    def forward(self, x):
        return x + self.pos
