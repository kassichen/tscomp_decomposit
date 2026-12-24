import torch
import torch.nn as nn
import torch.nn.functional as F


class PostprocessingComponent(nn.Module):
    """Task-specific projection, denormalization, and output rearrangement."""

    FORECAST_TASKS = {"long_term_forecast", "short_term_forecast"}

    def __init__(self, configs):
        super().__init__()
        self.task_name = configs.task_name
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.enc_in = configs.enc_in

        if self.task_name in self.FORECAST_TASKS:
            self.projection = nn.Linear(
                configs.d_model, configs.pred_len, bias=True
            )
        elif self.task_name == "imputation":
            self.projection = nn.Linear(
                configs.d_model, configs.seq_len, bias=True
            )
        elif self.task_name == "anomaly_detection":
            self.projection = nn.Linear(
                configs.d_model, configs.seq_len, bias=True
            )
        elif self.task_name == "classification":
            self.act = F.gelu
            self.dropout = nn.Dropout(configs.dropout)
            self.projection = nn.Linear(
                configs.d_model * configs.enc_in, configs.num_class
            )
        else:
            raise ValueError(f"Unsupported task_name: {self.task_name}")

    @staticmethod
    def _denormalize(output, means, stdev):
        if means is None or stdev is None:
            raise ValueError(
                "means and stdev are required for forecast, imputation, "
                "and anomaly detection outputs"
            )
        if means.ndim != 3 or stdev.ndim != 3:
            raise ValueError("means and stdev must have shape [B, 1, N]")
        if means.shape[1] != 1 or stdev.shape[1] != 1:
            raise ValueError("means and stdev must have shape [B, 1, N]")
        if output.shape[2] != means.shape[2] or output.shape[2] != stdev.shape[2]:
            raise ValueError(
                "The output variate dimension must match means/stdev: "
                f"output={output.shape[2]}, means={means.shape[2]}, "
                f"stdev={stdev.shape[2]}"
            )

        temporal_length = output.shape[1]
        scale = stdev[:, 0, :].unsqueeze(1).repeat(1, temporal_length, 1)
        offset = means[:, 0, :].unsqueeze(1).repeat(1, temporal_length, 1)
        return output * scale + offset

    def forward(self, encoded, means=None, stdev=None):
        if encoded.ndim != 3:
            raise ValueError(
                "encoded must have shape [B, N, d_model], "
                f"got {tuple(encoded.shape)}"
            )

        if self.task_name == "classification":
            output = self.act(encoded)
            output = self.dropout(output)
            output = output.reshape(output.shape[0], -1)
            return self.projection(output)

        projected = self.projection(encoded)
        output = projected.permute(0, 2, 1)
        variate_count = encoded.shape[1]
        output = output[:, :, :variate_count]
        output = self._denormalize(output, means, stdev)

        if self.task_name in self.FORECAST_TASKS:
            output = output[:, -self.pred_len:, :]
        return output
