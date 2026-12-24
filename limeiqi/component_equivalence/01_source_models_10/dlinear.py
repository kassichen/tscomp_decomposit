"""
DLinear Backbone for TSGym Agent Dev

Migrated from: knowledge_base/methods/backbone/mlp/DLinear
Reference Paper: Are Transformers Effective for Time Series Forecasting? (AAAI 2023)

Key features:
- Series Decomposition: Moving average for trend extraction
- Linear Projection: Simple linear layers for seasonal and trend
- Individual Mode: Per-channel linear layers
"""

import torch
import torch.nn as nn
from typing import Optional, Tuple, Dict, Any



class MovingAvg(nn.Module):
    """Moving average block to highlight the trend of time series."""

    def __init__(self, kernel_size: int, stride: int = 1):
        super(MovingAvg, self).__init__()
        self.kernel_size = kernel_size
        self.avg = nn.AvgPool1d(kernel_size=kernel_size, stride=stride, padding=0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Input tensor (B, L, C)
        Returns:
            Smoothed tensor (B, L, C)
        """
        # Padding on both ends of time series
        front = x[:, 0:1, :].repeat(1, (self.kernel_size - 1) // 2, 1)
        end = x[:, -1:, :].repeat(1, (self.kernel_size - 1) // 2, 1)
        x = torch.cat([front, x, end], dim=1)
        x = self.avg(x.permute(0, 2, 1))
        x = x.permute(0, 2, 1)
        return x


class SeriesDecomp(nn.Module):
    """Series decomposition block."""

    def __init__(self, kernel_size: int):
        super(SeriesDecomp, self).__init__()
        self.moving_avg = MovingAvg(kernel_size, stride=1)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Decompose time series into seasonal and trend components.

        Args:
            x: Input tensor (B, L, C)

        Returns:
            seasonal: Seasonal component (B, L, C)
            trend: Trend component (B, L, C)
        """
        trend = self.moving_avg(x)
        seasonal = x - trend
        return seasonal, trend


class DLinearBackbone(nn.Module):
    """
    DLinear Backbone for Time Series Forecasting.

    Decomposition-Linear: Simple yet effective baseline.

    Key features:
    - Series decomposition via moving average
    - Separate linear layers for seasonal and trend
    - Optional individual mode (per-channel)

    Args:
        seq_len: Input sequence length
        pred_len: Prediction length
        d_model: Model dimension (not used, for interface compatibility)
        enc_in: Number of input channels
        individual: Whether to use per-channel linear layers
        kernel_size: Kernel size for moving average decomposition
    """

    @classmethod
    def get_required_params(cls) -> Dict[str, Any]:
        """Declare DLinear-specific parameters."""
        return {
            'individual': False,
            'kernel_size': 25,
        }

    def _build(self):
        """Build the DLinear network."""
        # Input projection
        self.input_proj = nn.Linear(self.d_model, self.enc_in)

        # Series decomposition
        self.decomposition = SeriesDecomp(self.kernel_size)

        # Linear layers
        if self.individual:
            self.Linear_Seasonal = nn.ModuleList([
                nn.Linear(self.seq_len, self.pred_len) for _ in range(self.enc_in)
            ])
            self.Linear_Trend = nn.ModuleList([
                nn.Linear(self.seq_len, self.pred_len) for _ in range(self.enc_in)
            ])
        else:
            self.Linear_Seasonal = nn.Linear(self.seq_len, self.pred_len)
            self.Linear_Trend = nn.Linear(self.seq_len, self.pred_len)

    def forward(
        self,
        x: torch.Tensor,
        attn_mask: Optional[torch.Tensor] = None,
        tau: Optional[torch.Tensor] = None,
        delta: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, None]:
        """
        Forward pass.

        Args:
            x: Input tensor (B, L, d_model)
            attn_mask: Not used
            tau: Not used
            delta: Not used

        Returns:
            output: Output tensor (B, pred_len, enc_in)
            None: No attention weights
        """
        B, L, D = x.shape

        # Project input to enc_in channels
        x = self.input_proj(x)  # (B, L, enc_in)

        # Series decomposition
        seasonal, trend = self.decomposition(x)  # (B, L, enc_in)

        # Permute for linear layers: (B, L, C) -> (B, C, L)
        seasonal = seasonal.permute(0, 2, 1)
        trend = trend.permute(0, 2, 1)

        # Linear projection
        if self.individual:
            seasonal_output = torch.zeros(
                [B, self.enc_in, self.pred_len],
                dtype=seasonal.dtype, device=seasonal.device
            )
            trend_output = torch.zeros(
                [B, self.enc_in, self.pred_len],
                dtype=trend.dtype, device=trend.device
            )
            for i in range(self.enc_in):
                seasonal_output[:, i, :] = self.Linear_Seasonal[i](seasonal[:, i, :])
                trend_output[:, i, :] = self.Linear_Trend[i](trend[:, i, :])
        else:
            seasonal_output = self.Linear_Seasonal(seasonal)
            trend_output = self.Linear_Trend(trend)

        # Combine seasonal and trend
        output = seasonal_output + trend_output  # (B, C, pred_len)

        # Permute back: (B, C, pred_len) -> (B, pred_len, C)
        output = output.permute(0, 2, 1)

        return output, None