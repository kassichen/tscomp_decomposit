import torch
import torch.nn as nn


class InputEmbedding(nn.Module):
    """输入通道混合投影：(B, L, C) -> (B, L, d_model)。"""

    def __init__(self, configs):
        super().__init__()
        self.embed = nn.Linear(configs.enc_in, configs.d_model)

    def forward(self, x):
        # x: (B, L, C)
        return self.embed(x)
