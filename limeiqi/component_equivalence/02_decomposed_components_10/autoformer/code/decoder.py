import torch
import torch.nn as nn

from common import MyLayerNorm, SeriesDecomposition
from encoder import AutoCorrelation, AutoCorrelationLayer


class DecoderLayer(nn.Module):
    def __init__(
        self,
        self_attention,
        cross_attention,
        d_model,
        c_out,
        d_ff=None,
        moving_avg=25,
        dropout=0.1,
        activation="relu",
    ):
        super().__init__()
        d_ff = d_ff or 4 * d_model
        self.self_attention = self_attention
        self.cross_attention = cross_attention
        self.conv1 = nn.Conv1d(d_model, d_ff, kernel_size=1, bias=False)
        self.conv2 = nn.Conv1d(d_ff, d_model, kernel_size=1, bias=False)
        self.decomp1 = SeriesDecomposition(moving_avg)
        self.decomp2 = SeriesDecomposition(moving_avg)
        self.decomp3 = SeriesDecomposition(moving_avg)
        self.dropout = nn.Dropout(dropout)
        self.projection = nn.Conv1d(
            d_model,
            c_out,
            kernel_size=3,
            stride=1,
            padding=1,
            padding_mode="circular",
            bias=False,
        )
        self.activation = nn.functional.relu if activation == "relu" else nn.functional.gelu

    def forward(self, x, cross, x_mask=None, cross_mask=None):
        self_out = self.self_attention(x, x, x, attn_mask=x_mask)[0]
        x = x + self.dropout(self_out)
        x, trend1 = self.decomp1(x)
        cross_out = self.cross_attention(x, cross, cross, attn_mask=cross_mask)[0]
        x = x + self.dropout(cross_out)
        x, trend2 = self.decomp2(x)
        y = self.dropout(self.activation(self.conv1(y.transpose(-1, 1))))
        y = self.dropout(self.conv2(y).transpose(-1, 1))
        x, trend3 = self.decomp3(x + y)
        residual_trend = trend1 + trend2 + trend3
        residual_trend = self.projection(residual_trend.permute(0, 2, 1)).transpose(1, 2)
        return x, residual_trend


class Decoder(nn.Module):
    def __init__(self, layers, norm_layer=None, projection=None):
        super().__init__()
        self.layers = nn.ModuleList(layers)
        self.norm = norm_layer
        self.projection = projection

    @staticmethod
    def _align_trend_channels(trend, target_channels):
        if trend is None:
            raise ValueError("Decoder requires trend initialization.")
        current = trend.shape[-1]
        if current == target_channels:
            return trend
        if current > target_channels:
            return trend[..., :target_channels]
        padding = trend.new_zeros(*trend.shape[:-1], target_channels - current)
        return torch.cat([trend, padding], dim=-1)

    def forward(self, x, cross, x_mask=None, cross_mask=None, trend=None):
        for layer in self.layers:
            x, residual_trend = layer(x, cross, x_mask=x_mask, cross_mask=cross_mask)
            trend = self._align_trend_channels(trend, residual_trend.shape[-1])
            trend = trend + residual_trend
        if self.norm is not None:
            x = self.norm(x)
        if self.projection is not None:
            x = self.projection(x)
        return x, trend


class DecoderComponent(nn.Module):
    def __init__(
        self,
        d_model,
        c_out,
        n_heads,
        d_ff,
        d_layers,
        moving_avg,
        dropout,
        activation,
        factor,
    ):
        super().__init__()
        layers = []
        for _ in range(d_layers):
            self_attention = AutoCorrelationLayer(
                AutoCorrelation(
                    True,
                    factor,
                    attention_dropout=dropout,
                    output_attention=False,
                ),
                d_model,
                n_heads,
            )
            cross_attention = AutoCorrelationLayer(
                AutoCorrelation(
                    False,
                    factor,
                    attention_dropout=dropout,
                    output_attention=False,
                ),
                d_model,
                n_heads,
            )
            layers.append(
                DecoderLayer(
                    self_attention,
                    cross_attention,
                    d_model,
                    c_out,
                    d_ff,
                    moving_avg,
                    dropout,
                    activation,
                )
            )
        self.decoder = Decoder(
            layers,
            norm_layer=MyLayerNorm(d_model),
            projection=nn.Linear(d_model, c_out, bias=True),
        )

    def forward(self, x, cross, trend, x_mask=None, cross_mask=None):
        return self.decoder(
            x,
            cross,
            x_mask=x_mask,
            cross_mask=cross_mask,
            trend=trend,
        )


class NoOpDecoder(nn.Module):
    """Explicit pass-through used when the task has no decoder."""

    def forward(self, x, cross=None, trend=None, x_mask=None, cross_mask=None):
        return x, torch.zeros_like(trend) if trend is not None else None
