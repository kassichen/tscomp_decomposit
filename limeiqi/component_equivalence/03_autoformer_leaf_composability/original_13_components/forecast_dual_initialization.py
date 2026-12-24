"""Autoformer forecast dual-branch initialization.

Source: Autoformer.py, Model.forecast seasonal_init/trend_init/mean construction.
Input: x_enc (B, L_enc, C), x_dec (B, L_dec, C), where L_dec=label_len+pred_len.
Output: seasonal_init and trend_init, each (B, L_dec, C).
No adapter is used.
"""
import torch
import torch.nn as nn

from series_decomposition import SeriesDecomposition


class ForecastDualInitialization(nn.Module):
    def __init__(self, kernel_size, label_len, pred_len, **kwargs):
        super().__init__()
        self.label_len = label_len
        self.pred_len = pred_len
        self.decomp = SeriesDecomposition(kernel_size)

    def forward(self, x_enc, x_dec):
        mean = torch.mean(x_enc, dim=1).unsqueeze(1).repeat(1, self.pred_len, 1)
        zeros = torch.zeros(
            [x_dec.shape[0], self.pred_len, x_dec.shape[2]], device=x_enc.device,
            dtype=x_enc.dtype,
        )
        seasonal_init, trend_init = self.decomp(x_enc)
        trend_init = torch.cat([trend_init[:, -self.label_len:, :], mean], dim=1)
        seasonal_init = torch.cat([seasonal_init[:, -self.label_len:, :], zeros], dim=1)
        return seasonal_init, trend_init
