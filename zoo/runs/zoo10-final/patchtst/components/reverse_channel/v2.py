import torch
import torch.nn as nn


class reverse_channel(nn.Module):
    """(B*C, H) -> (B, H, C): unfold the channel dimension folded into batch."""

    def __init__(self, configs):
        super().__init__()
        self.n_vars = configs.enc_in

    def forward(self, x):
        b = x.shape[0] // self.n_vars
        return x.reshape(b, self.n_vars, -1).permute(0, 2, 1)
