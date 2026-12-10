import torch
import torch.nn as nn


class output_head(nn.Module):
    def __init__(self, configs):
        super().__init__()
        self.head = nn.Linear(configs.seq_len, configs.pred_len)

    def forward(self, x):
        # x: (B, L, C) -> (B, C, L) -> Linear(L->H) -> (B, C, H) -> (B, H, C)
        y = self.head(x.permute(0, 2, 1))
        return y.permute(0, 2, 1)
