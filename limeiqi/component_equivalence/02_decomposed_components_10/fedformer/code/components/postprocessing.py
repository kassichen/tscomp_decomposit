import torch
import torch.nn as nn
import torch.nn.functional as F


class Postprocessing(nn.Module):
    """Task-specific FEDformer output heads and forecast fusion."""

    def __init__(self, configs):
        super().__init__()
        self.task_name = configs.task_name
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len

        if self.task_name == "imputation":
            self.projection = nn.Linear(
                configs.d_model,
                configs.c_out,
                bias=True,
            )
        elif self.task_name == "anomaly_detection":
            self.projection = nn.Linear(
                configs.d_model,
                configs.c_out,
                bias=True,
            )
        elif self.task_name == "classification":
            self.act = F.gelu
            self.dropout = nn.Dropout(configs.dropout)
            self.projection = nn.Linear(
                configs.d_model * configs.seq_len,
                configs.num_class,
            )

    def forecast(self, seasonal_part, trend_part):
        dec_out = trend_part + seasonal_part
        return dec_out[:, -self.pred_len:, :]

    def imputation(self, encoded_enc_out):
        return self.projection(encoded_enc_out)

    def anomaly_detection(self, encoded_enc_out):
        return self.projection(encoded_enc_out)

    def classification(self, encoded_enc_out, x_mark_enc):
        output = self.act(encoded_enc_out)
        output = self.dropout(output)
        output = output * x_mark_enc.unsqueeze(-1)
        output = output.reshape(output.shape[0], -1)
        return self.projection(output)

    def forward(
        self,
        task_name,
        seasonal_part=None,
        trend_part=None,
        encoded_enc_out=None,
        x_mark_enc=None,
    ):
        if task_name in (
            "long_term_forecast",
            "short_term_forecast",
        ):
            if seasonal_part is None or trend_part is None:
                raise ValueError(
                    "Forecast postprocessing requires seasonal_part and trend_part"
                )
            return self.forecast(seasonal_part, trend_part)

        if task_name == "imputation":
            if encoded_enc_out is None:
                raise ValueError(
                    "Imputation postprocessing requires encoded_enc_out"
                )
            return self.imputation(encoded_enc_out)

        if task_name == "anomaly_detection":
            if encoded_enc_out is None:
                raise ValueError(
                    "Anomaly-detection postprocessing requires encoded_enc_out"
                )
            return self.anomaly_detection(encoded_enc_out)

        if task_name == "classification":
            if encoded_enc_out is None or x_mark_enc is None:
                raise ValueError(
                    "Classification postprocessing requires encoded_enc_out "
                    "and x_mark_enc"
                )
            return self.classification(encoded_enc_out, x_mark_enc)

        return None
