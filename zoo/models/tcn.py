"""TCN：两层深度可分离膨胀卷积（逐通道独立）+ 线性输出头。"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class Model(nn.Module):
    def __init__(self, configs):
        super().__init__()
        c = configs.enc_in
        self.conv1 = nn.Conv1d(c, c, kernel_size=3, padding=2, dilation=2, groups=c)
        self.conv2 = nn.Conv1d(c, c, kernel_size=3, padding=1, dilation=1, groups=c)
        self.head = nn.Linear(configs.seq_len, configs.pred_len)

    def forward(self, x):
        # x: (B, L, C)
        h = x.permute(0, 2, 1)                  # (B, C, L)
        # padding=2, dilation=2, kernel=3 时输出长度正好仍是 L（2*2 - 2*(3-1) = 0）
        h = F.gelu(self.conv1(h))
        h = F.gelu(self.conv2(h))
        h = h.permute(0, 2, 1)                  # (B, L, C)
        y = self.head(h.permute(0, 2, 1))        # (B, C, H)
        return y.permute(0, 2, 1)                # (B, H, C)
