import torch
import torch.nn as nn


class instance_last_shift(nn.Module):
    """Instance-level last-value shift (detached) for NLinear-style de-trending.

    Subtracts the last time step of each window (detached, no gradient) from the
    whole window, turning the input into an increment representation. The shift
    value is stored on ``self.last`` so downstream components can add it back.
    """

    def __init__(self, configs):
        super().__init__()
        self.last = None

    def forward(self, x):
        # x: (B, L, C)
        self.last = x[:, -1:, :].detach()  # (B, 1, C)
        return x - self.last
