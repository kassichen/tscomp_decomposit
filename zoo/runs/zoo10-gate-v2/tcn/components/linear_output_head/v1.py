import torch
import torch.nn as nn


class linear_output_head(nn.Module):
    def __init__(self, configs):
        super().__init__()
        self.head = nn.Linear(configs.seq_len, configs.pred_len)

    def forward(self, x):
        # x: (B, C, L) -> (B, C, H) -> (B, H, C)
        y = self.head(x)
        return y.permute(0, 2, 1)
