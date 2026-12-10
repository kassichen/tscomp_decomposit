"""iTransformer：把变量当 token（倒置注意力），时间维压成每个变量的特征维。

与官方实现一致的核心：Linear(L -> d) 作用于每个变量的整条历史，
注意力在变量之间做（建模多变量相关性），输出头把 d 映射回 H 步。
"""

import torch
import torch.nn as nn


class Model(nn.Module):
    def __init__(self, configs):
        super().__init__()
        self.embed = nn.Linear(configs.seq_len, configs.d_model)
        self.pos = nn.Parameter(torch.randn(1, configs.enc_in, configs.d_model) * 0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=configs.d_model, nhead=configs.n_heads,
            dim_feedforward=configs.d_ff, dropout=configs.dropout,
            activation=configs.activation, batch_first=True)
        self.encoder = nn.TransformerEncoder(layer, num_layers=configs.e_layers)
        self.head = nn.Linear(configs.d_model, configs.pred_len)

    def forward(self, x):
        # x: (B, L, C)
        h = x.permute(0, 2, 1)                  # (B, C, L)  变量当 token
        h = self.embed(h) + self.pos            # (B, C, d)
        h = self.encoder(h)                     # (B, C, d)
        y = self.head(h)                        # (B, C, H)
        return y.permute(0, 2, 1)               # (B, H, C)
