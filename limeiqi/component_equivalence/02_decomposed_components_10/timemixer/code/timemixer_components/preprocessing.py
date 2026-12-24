import torch
import torch.nn as nn

from .common import Normalize, series_decomp


class Preprocessing(nn.Module):
    def __init__(self, configs):
        super().__init__()
        self.configs = configs
        self.normalize_layers = nn.ModuleList(
            [
                Normalize(
                    configs.enc_in,
                    affine=True,
                    non_norm=configs.use_norm == 0,
                )
                for _ in range(configs.down_sampling_layers + 1)
            ]
        )
        self.preprocess = series_decomp(configs.moving_avg)

    def _multi_scale_process_inputs(self, x_enc, x_mark_enc):
        method = self.configs.down_sampling_method
        if method == "max":
            down_pool = nn.MaxPool1d(
                self.configs.down_sampling_window, return_indices=False
            )
        elif method == "avg":
            down_pool = nn.AvgPool1d(self.configs.down_sampling_window)
        elif method == "conv":
            padding = 1 if torch.__version__ >= "1.5.0" else 2
            down_pool = nn.Conv1d(
                in_channels=self.configs.enc_in,
                out_channels=self.configs.enc_in,
                kernel_size=3,
                padding=padding,
                stride=self.configs.down_sampling_window,
                padding_mode="circular",
                bias=False,
            )
        else:
            return x_enc, x_mark_enc

        x_enc = x_enc.permute(0, 2, 1)
        x_enc_ori = x_enc
        x_mark_enc_mark_ori = x_mark_enc

        x_enc_sampling_list = [x_enc.permute(0, 2, 1)]
        x_mark_sampling_list = []
        if x_mark_enc is not None:
            x_mark_sampling_list.append(x_mark_enc)

        for _ in range(self.configs.down_sampling_layers):
            x_enc_sampling = down_pool(x_enc_ori)
            x_enc_sampling_list.append(x_enc_sampling.permute(0, 2, 1))
            x_enc_ori = x_enc_sampling

            if x_mark_enc is not None:
                x_mark_sampling_list.append(
                    x_mark_enc_mark_ori[:, :: self.configs.down_sampling_window, :]
                )
                x_mark_enc_mark_ori = x_mark_enc_mark_ori[
                    :, :: self.configs.down_sampling_window, :
                ]

        x_mark_enc = x_mark_sampling_list if x_mark_enc is not None else None
        return x_enc_sampling_list, x_mark_enc

    def _reshape_channel_independent(self, x):
        batch, length, features = x.size()
        return x.permute(0, 2, 1).contiguous().reshape(
            batch * features, length, 1
        )

    def _repeat_marks(self, x_mark, feature_count):
        return x_mark.repeat(feature_count, 1, 1)

    def process(
        self,
        task_name,
        x_enc,
        x_mark_enc=None,
        mask=None,
    ):
        batch_size = x_enc.size(0)
        state = {
            "task_name": task_name,
            "batch_size": batch_size,
            "original_mark": x_mark_enc,
            "values": [],
            "marks": [],
            "seasonal": None,
            "trends": None,
            "mask_means": None,
            "mask_stdev": None,
        }

        if task_name == "imputation":
            means = torch.sum(x_enc, dim=1) / torch.sum(mask == 1, dim=1)
            means = means.unsqueeze(1).detach()
            x_enc = x_enc - means
            x_enc = x_enc.masked_fill(mask == 0, 0)
            stdev = torch.sqrt(
                torch.sum(x_enc * x_enc, dim=1)
                / torch.sum(mask == 1, dim=1)
                + 1e-5
            )
            stdev = stdev.unsqueeze(1).detach()
            x_enc = x_enc / stdev
            state["mask_means"] = means
            state["mask_stdev"] = stdev

        x_scales, mark_scales = self._multi_scale_process_inputs(
            x_enc, x_mark_enc
        )

        if task_name in ("long_term_forecast", "short_term_forecast"):
            normalized_scales = []
            for index, x in enumerate(x_scales):
                x = self.normalize_layers[index](x, "norm")
                normalized_scales.append(x)

            seasonal_scales = []
            trend_scales = []
            for x in normalized_scales:
                feature_count = x.size(2)
                if self.configs.channel_independence:
                    state["values"].append(self._reshape_channel_independent(x))
                    if mark_scales is not None:
                        state["marks"].append(
                            self._repeat_marks(mark_scales[len(state["values"]) - 1], feature_count)
                        )
                else:
                    seasonal, trend = self.preprocess(x)
                    seasonal_scales.append(seasonal)
                    trend_scales.append(trend)
                    state["values"].append(x)
                    if mark_scales is not None:
                        state["marks"].append(mark_scales[len(state["values"]) - 1])

            if not self.configs.channel_independence:
                state["seasonal"] = seasonal_scales
                state["trends"] = trend_scales

        elif task_name == "anomaly_detection":
            for index, x in enumerate(x_scales):
                x = self.normalize_layers[index](x, "norm")
                if self.configs.channel_independence:
                    state["values"].append(self._reshape_channel_independent(x))
                else:
                    state["values"].append(x)

        elif task_name == "imputation":
            for index, x in enumerate(x_scales):
                feature_count = x.size(2)
                if self.configs.channel_independence:
                    state["values"].append(self._reshape_channel_independent(x))
                    if mark_scales is not None:
                        state["marks"].append(
                            self._repeat_marks(mark_scales[index], feature_count)
                        )
                else:
                    state["values"].append(x)
                    if mark_scales is not None:
                        state["marks"].append(mark_scales[index])

        elif task_name == "classification":
            for index, x in enumerate(x_scales):
                state["values"].append(x)

        else:
            raise ValueError("Other tasks implemented yet")

        return state

    def denormalize(self, x, scale_index=0):
        return self.normalize_layers[scale_index](x, "denorm")
