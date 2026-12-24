import torch
import torch.nn as nn


class Postprocessing(nn.Module):
    """Fuse the two forecast branches and restore the public tensor layout."""

    def __init__(self):
        super().__init__()

    def forward(self, seasonal_output: torch.Tensor, trend_output: torch.Tensor):
        if seasonal_output.shape != trend_output.shape:
            raise ValueError(
                "seasonal_output and trend_output must have identical shapes, got "
                f"{tuple(seasonal_output.shape)} and {tuple(trend_output.shape)}"
            )
        if seasonal_output.ndim != 3:
            raise ValueError(
                "Expected branch outputs with shape [B, enc_in, pred_len], "
                f"got {tuple(seasonal_output.shape)}"
            )
        output = seasonal_output + trend_output
        return output.permute(0, 2, 1)
