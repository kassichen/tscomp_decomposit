import torch
import torch.nn as nn


class variable_position_encoding(nn.Module):
    def __init__(self, configs):
        super().__init__()
        self.pos = nn.Parameter(torch.randn(1, configs.enc_in, configs.d_model) * 0.02)

    def forward(self, x):
        return x + self.pos
