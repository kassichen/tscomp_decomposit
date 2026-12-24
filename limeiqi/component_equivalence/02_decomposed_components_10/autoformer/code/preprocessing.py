import torch
import torch.nn as nn

from common import SeriesDecomposition


class Preprocessing(nn.Module):
    """Forecast-only trend/seasonal initialization."""

    def __init__(self, moving_avg, pred_len, label_len):
        super().__init__()
        self.pred_len = pred_len
        self.label_len = label_len
        self.decomposition = SeriesDecomposition(moving_avg)

    def forward(self, x_enc, x_dec=None):
        mean = torch.mean(x_enc, dim=1, keepdim=True).repeat(1, self.pred_len, 1)
        zeros = torch.zeros(
            x_enc.shape[0],
            self.pred_len,
            x_dec.shape[2] if x_dec is not None else x_enc.shape[2],
            device=x_enc.device,
            dtype=x_enc.dtype,
        )
        seasonal_init, trend_init = self.decomposition(x_enc)
        trend_init = torch.cat([trend_init[:, -self.label_len:, :], mean], dim=1)
        seasonal_init = torch.cat([seasonal_init[:, -self.label_len:, :], zeros], dim=1)
        return {
            "seasonal_init": seasonal_init,
            "trend_init": trend_init,
            "mean": mean,
            "zeros": zeros,
        }


class NoOpPreprocessing(nn.Module):
    """Explicit identity implementation for non-forecast tasks."""

    def forward(self, x_enc, x_dec=None):
        return {
            "seasonal_init": x_enc,
            "trend_init": x_enc,
            "mean": x_enc.new_zeros((x_enc.shape[0], 0, x_enc.shape[2])),
            "zeros": x_enc.new_zeros((x_enc.shape[0], 0, x_enc.shape[2])),
        }
