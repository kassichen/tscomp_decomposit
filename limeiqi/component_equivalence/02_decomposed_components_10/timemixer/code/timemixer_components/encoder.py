import torch
import torch.nn as nn

from .common import (
    DFT_series_decomp,
    MultiScaleSeasonMixing,
    MultiScaleTrendMixing,
    series_decomp,
)


class PastDecomposableMixing(nn.Module):
    def __init__(self, configs):
        super().__init__()
        self.channel_independence = configs.channel_independence

        if configs.decomp_method == "moving_avg":
            self.decomposition = series_decomp(configs.moving_avg)
        elif configs.decomp_method == "dft_decomp":
            self.decomposition = DFT_series_decomp(configs.top_k)
        else:
            raise ValueError("decompsition is error")

        if not configs.channel_independence:
            self.cross_layer = nn.Sequential(
                nn.Linear(configs.d_model, configs.d_ff),
                nn.GELU(),
                nn.Linear(configs.d_ff, configs.d_model),
            )

        self.mixing_multi_scale_season = MultiScaleSeasonMixing(configs)
        self.mixing_multi_scale_trend = MultiScaleTrendMixing(configs)
        self.out_cross_layer = nn.Sequential(
            nn.Linear(configs.d_model, configs.d_ff),
            nn.GELU(),
            nn.Linear(configs.d_ff, configs.d_model),
        )

    def forward(self, x_list):
        length_list = [x.size(1) for x in x_list]
        season_list = []
        trend_list = []

        for x in x_list:
            season, trend = self.decomposition(x)
            if not self.channel_independence:
                season = self.cross_layer(season)
                trend = self.cross_layer(trend)
            season_list.append(season.permute(0, 2, 1))
            trend_list.append(trend.permute(0, 2, 1))

        out_season_list = self.mixing_multi_scale_season(season_list)
        out_trend_list = self.mixing_multi_scale_trend(trend_list)

        out_list = []
        for original, out_season, out_trend, length in zip(
            x_list, out_season_list, out_trend_list, length_list
        ):
            out = out_season + out_trend
            if self.channel_independence:
                out = original + self.out_cross_layer(out)
            out_list.append(out[:, :length, :])
        return out_list


class Encoder(nn.Module):
    def __init__(self, configs):
        super().__init__()
        self.layer = configs.e_layers
        self.pdm_blocks = nn.ModuleList(
            [PastDecomposableMixing(configs) for _ in range(configs.e_layers)]
        )

    def forward(self, enc_out_list):
        for block in self.pdm_blocks:
            enc_out_list = block(enc_out_list)
        return enc_out_list
