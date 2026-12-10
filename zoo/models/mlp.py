"""MLP：两层全连接基线。把长度为 L 的窗口经隐层压到 H 步预测。"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class Model(nn.Module):
    def __init__(self, configs):
        super().__init__()
        self.fc1 = nn.Linear(configs.seq_len, configs.hidden)
        self.fc2 = nn.Linear(configs.hidden, configs.pred_len)

    def forward(self, x):
        # x: (B, L, C)
        h = x.permute(0, 2, 1)              # (B, C, L)
        h = F.gelu(self.fc1(h))             # (B, C, hidden)
        y = self.fc2(h)                     # (B, C, H)
        return y.permute(0, 2, 1)           # (B, H, C)
