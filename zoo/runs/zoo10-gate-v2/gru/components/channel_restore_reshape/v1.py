import torch
import torch.nn as nn


class channel_restore_reshape(nn.Module):
    def __init__(self, configs):
        super().__init__()
        self.n_vars = configs.enc_in

    def forward(self, x):
        # x: (B*C, H) -> (B, H, C)
        b = x.shape[0] // self.n_vars
        c = self.n_vars
        y = x.reshape(b, c, -1).permute(0, 2, 1)
        return y
