import torch
import torch.nn as nn


class InputProjection(nn.Module):
    """输入通道混合线性投影：将 (B, L, C) 映射到 (B, L, d_model)。"""

    def __init__(self, configs):
        super().__init__()
        self.embed = nn.Linear(configs.enc_in, configs.d_model)

    def forward(self, x):
        return self.embed(x)
