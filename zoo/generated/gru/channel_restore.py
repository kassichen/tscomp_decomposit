import torch
import torch.nn as nn


class channel_restore(nn.Module):
    def __init__(self, configs):
        super().__init__()
        self.n_vars = configs.enc_in

    def forward(self, x):
        # x: (B*C, H) -> (B, H, C)
        b_c, h = x.shape
        c = self.n_vars
        b = b_c // c
        y = x.reshape(b, c, h).permute(0, 2, 1)
        return y
