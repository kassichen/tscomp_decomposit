import torch
import torch.nn as nn
import torch.nn.functional as F


class TimeMixing(nn.Module):
    def __init__(self, configs):
        super().__init__()
        self.time_fc1 = nn.Linear(configs.seq_len, configs.hidden)
        self.time_fc2 = nn.Linear(configs.hidden, configs.seq_len)

    def forward(self, x):
        # x: (B, L, C)
        h = x.permute(0, 2, 1)                                  # (B, C, L)
        h = h + self.time_fc2(F.gelu(self.time_fc1(h)))         # 时间维混合 + 残差
        return h.permute(0, 2, 1)                               # (B, L, C)


time_mixing = TimeMixing
