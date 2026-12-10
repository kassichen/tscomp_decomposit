import torch
import torch.nn as nn


class variable_embedding(nn.Module):
    """变量当 token 的嵌入：把每个变量的整条 L 步历史经 Linear(L, d) 投影为 d 维表示。"""

    def __init__(self, configs):
        super().__init__()
        self.embed = nn.Linear(configs.seq_len, configs.d_model)

    def forward(self, x):
        # x: (B, L, C)
        h = x.permute(0, 2, 1)   # (B, C, L)  变量当 token
        h = self.embed(h)        # (B, C, d)
        return h
