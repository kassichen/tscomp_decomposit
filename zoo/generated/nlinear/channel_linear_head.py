import torch
import torch.nn as nn


class channel_linear_head(nn.Module):
    """Per-channel linear head: shared linear map over the time dimension.

    Input:  (B*C, L)  -- channels already folded into the batch dimension
    Output: (B*C, H)
    """

    def __init__(self, configs):
        super().__init__()
        self.linear = nn.Linear(configs.seq_len, configs.pred_len)

    def forward(self, x):
        return self.linear(x)
