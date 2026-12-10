import torch
import torch.nn as nn


class per_variable_prediction_head(nn.Module):
    """Per-variable prediction head: maps d-dim variate representation to H-step forecast.

    Input:  (B, C, d)
    Output: (B, H, C)
    """

    def __init__(self, configs):
        super().__init__()
        self.head = nn.Linear(configs.d_model, configs.pred_len)

    def forward(self, x):
        # x: (B, C, d)
        y = self.head(x)                 # (B, C, H)
        return y.permute(0, 2, 1)        # (B, H, C)
