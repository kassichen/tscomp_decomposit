import torch
import torch.nn as nn
import torch.nn.functional as F


class feature_mixing_mlp(nn.Module):
    """沿通道维 C 的特征混合 MLP：Linear(C->hidden) -> GELU -> Linear(hidden->C)，带残差。

    输入/输出形状均为 (B, L, C)。
    """

    def __init__(self, configs):
        super().__init__()
        self.feat_fc1 = nn.Linear(configs.enc_in, configs.hidden)
        self.feat_fc2 = nn.Linear(configs.hidden, configs.enc_in)

    def forward(self, x):
        # x: (B, L, C)
        return x + self.feat_fc2(F.gelu(self.feat_fc1(x)))
