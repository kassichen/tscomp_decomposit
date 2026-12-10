import torch
import torch.nn as nn


class reverse_channel(nn.Module):
    """Unfold the channel dimension that was folded into the batch dimension.

    Input : (B*C, H)
    Output: (B, H, C)

    The number of channels C is taken from configs.enc_in. The batch size B is
    inferred from the input tensor shape as x.shape[0] // C.
    """

    def __init__(self, configs):
        super().__init__()
        self.n_vars = configs.enc_in

    def forward(self, x):
        n_vars = self.n_vars
        b = x.shape[0] // n_vars
        # (B*C, H) -> (B, C, H)
        x = x.reshape(b, n_vars, x.shape[-1])
        # (B, C, H) -> (B, H, C)
        x = x.permute(0, 2, 1)
        return x
