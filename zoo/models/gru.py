"""GRU：循环编码器（逐通道独立），取最后一步隐状态做线性预测。"""

import torch
import torch.nn as nn


class Model(nn.Module):
    def __init__(self, configs):
        super().__init__()
        self.n_vars = configs.enc_in
        self.gru = nn.GRU(input_size=1, hidden_size=configs.hidden,
                          num_layers=1, batch_first=True)
        self.head = nn.Linear(configs.hidden, configs.pred_len)

    def forward(self, x):
        # x: (B, L, C) -> 通道独立: (B*C, L, 1)
        b, l, c = x.shape
        h = x.permute(0, 2, 1).reshape(b * c, l, 1)
        out, _ = self.gru(h)                    # (B*C, L, hidden)
        last = out[:, -1, :]                    # (B*C, hidden)
        y = self.head(last)                     # (B*C, H)
        y = y.reshape(b, c, -1).permute(0, 2, 1)
        return y                                # (B, H, C)
