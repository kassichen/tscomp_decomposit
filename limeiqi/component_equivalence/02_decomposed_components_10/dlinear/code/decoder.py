import torch
import torch.nn as nn


class Decoder(nn.Module):
    """Explicit no-op decoder slot preserving the encoder's forecast tuple."""

    def __init__(self):
        super().__init__()

    def forward(self, seasonal_output: torch.Tensor, trend_output: torch.Tensor):
        return seasonal_output, trend_output
