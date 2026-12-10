"""Transformer：经典编码器结构，通道混合（把 C 投影到 d_model 后做时间注意力）。

只保留 long_term_forecast 分支：输入投影 + 位置编码 + 单层编码器 + 最后时刻解码。
"""

import torch
import torch.nn as nn


class Model(nn.Module):
    def __init__(self, configs):
        super().__init__()
        self.embed = nn.Linear(configs.enc_in, configs.d_model)
        self.pos = nn.Parameter(torch.randn(1, configs.seq_len, configs.d_model) * 0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=configs.d_model, nhead=configs.n_heads,
            dim_feedforward=configs.d_ff, dropout=configs.dropout,
            activation=configs.activation, batch_first=True)
        self.encoder = nn.TransformerEncoder(layer, num_layers=configs.e_layers)
        # 最后时刻的 d_model 向量一次性映射到 H*C，再 reshape 成 (B,H,C)
        self.head = nn.Linear(configs.d_model, configs.pred_len * configs.enc_in)

    def forward(self, x):
        # x: (B, L, C)
        h = self.embed(x) + self.pos            # (B, L, d)
        h = self.encoder(h)                     # (B, L, d)
        y = self.head(h[:, -1, :])              # (B, H*C)
        return y.reshape(x.shape[0], self.head.out_features // x.shape[2], x.shape[2])
