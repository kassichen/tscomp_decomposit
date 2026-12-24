import torch
from torch import nn

class InstanceNormalization(nn.Module):
    def __init__(self, eps=1e-5):
        super().__init__()
        self.eps = eps

    def forward(self, x_enc):
        # x_enc: [B, L, D]
        means = x_enc.mean(dim=1, keepdim=True).detach()
        x_enc = x_enc - means
        stdev = torch.sqrt(torch.var(x_enc, dim=1, keepdim=True, unbiased=False) + self.eps)
        x_enc = x_enc / stdev
        # return normalized x_enc and the statistics for later denormalization
        return x_enc, means, stdev

class Denormalization(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, dec_out, means, stdev, pred_len):
        # dec_out: [B, pred_len, D]
        # means: [B, 1, D], stdev: [B, 1, D]
        dec_out = dec_out * stdev.repeat(1, pred_len, 1)
        dec_out = dec_out + means.repeat(1, pred_len, 1)
        return dec_out
