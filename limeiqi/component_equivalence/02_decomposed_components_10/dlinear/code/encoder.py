import torch
import torch.nn as nn


class Encoder(nn.Module):
    """Parallel seasonal and trend linear forecasting branches."""

    def __init__(
        self,
        seq_len: int,
        pred_len: int,
        enc_in: int,
        individual: bool = False,
    ):
        super().__init__()
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.enc_in = enc_in
        self.individual = individual

        if self.individual:
            self.Linear_Seasonal = nn.ModuleList(
                [nn.Linear(self.seq_len, self.pred_len) for _ in range(self.enc_in)]
            )
            self.Linear_Trend = nn.ModuleList(
                [nn.Linear(self.seq_len, self.pred_len) for _ in range(self.enc_in)]
            )
        else:
            self.Linear_Seasonal = nn.Linear(self.seq_len, self.pred_len)
            self.Linear_Trend = nn.Linear(self.seq_len, self.pred_len)

    def forward(self, seasonal: torch.Tensor, trend: torch.Tensor):
        if seasonal.ndim != 3 or trend.ndim != 3:
            raise ValueError(
                "Expected seasonal and trend with shape [B, L, enc_in]"
            )
        if seasonal.shape != trend.shape:
            raise ValueError(
                "seasonal and trend must have identical shapes, got "
                f"{tuple(seasonal.shape)} and {tuple(trend.shape)}"
            )

        batch_size, seq_len, channels = seasonal.shape
        if seq_len != self.seq_len:
            raise ValueError(
                f"Expected sequence length {self.seq_len}, got {seq_len}"
            )
        if channels != self.enc_in:
            raise ValueError(
                f"Expected {self.enc_in} channels, got {channels}"
            )

        seasonal = seasonal.permute(0, 2, 1)
        trend = trend.permute(0, 2, 1)

        if self.individual:
            seasonal_output = torch.zeros(
                [batch_size, self.enc_in, self.pred_len],
                dtype=seasonal.dtype,
                device=seasonal.device,
            )
            trend_output = torch.zeros(
                [batch_size, self.enc_in, self.pred_len],
                dtype=trend.dtype,
                device=trend.device,
            )
            for channel in range(self.enc_in):
                seasonal_output[:, channel, :] = self.Linear_Seasonal[channel](
                    seasonal[:, channel, :]
                )
                trend_output[:, channel, :] = self.Linear_Trend[channel](
                    trend[:, channel, :]
                )
        else:
            seasonal_output = self.Linear_Seasonal(seasonal)
            trend_output = self.Linear_Trend(trend)

        return seasonal_output, trend_output
