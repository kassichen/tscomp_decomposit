import torch
import torch.nn as nn


class Transpose(nn.Module):
    def __init__(self, *dims, contiguous=False):
        super().__init__()
        self.dims, self.contiguous = dims, contiguous

    def forward(self, x):
        if self.contiguous:
            return x.transpose(*self.dims).contiguous()
        else:
            return x.transpose(*self.dims)


class EncoderBatchNorm(nn.Module):
    """
    Encoder output normalization: Transpose(1,2) -> BatchNorm1d(d_model) -> Transpose(1,2)
    Input/Output: (B, patch_num, d_model) -> (B, patch_num, d_model)
    """

    def __init__(self, configs):
        super().__init__()
        self.d_model = configs.d_model
        self.norm = nn.Sequential(
            Transpose(1, 2),
            nn.BatchNorm1d(configs.d_model),
            Transpose(1, 2),
        )

    def forward(self, x):
        return self.norm(x)
