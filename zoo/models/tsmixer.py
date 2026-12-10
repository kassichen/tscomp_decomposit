"""TSMixer-lite：时间混合 MLP + 特征混合 MLP，各带残差（Chen et al., TMLR 2023）。

官方 TSMixer 会堆多层并加 BatchNorm；这里保留「时间混合 -> 特征混合 -> 输出头」
这条主链，去掉训练期才需要的归一化层，便于做等价检验。
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class Model(nn.Module):
    def __init__(self, configs):
        super().__init__()
        self.time_fc1 = nn.Linear(configs.seq_len, configs.hidden)
        self.time_fc2 = nn.Linear(configs.hidden, configs.seq_len)
        self.feat_fc1 = nn.Linear(configs.enc_in, configs.hidden)
        self.feat_fc2 = nn.Linear(configs.hidden, configs.enc_in)
        self.head = nn.Linear(configs.seq_len, configs.pred_len)

    def forward(self, x):
        # x: (B, L, C)
        h = x.permute(0, 2, 1)                       # (B, C, L)
        h = h + self.time_fc2(F.gelu(self.time_fc1(h)))     # 时间维混合 + 残差
        f = h.permute(0, 2, 1)                       # (B, L, C)
        f = f + self.feat_fc2(F.gelu(self.feat_fc1(f)))     # 通道维混合 + 残差
        y = self.head(f.permute(0, 2, 1))             # (B, C, H)
        return y.permute(0, 2, 1)                    # (B, H, C)
