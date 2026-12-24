import torch
import torch.nn as nn
import torch.nn.functional as F


class Postprocessing(nn.Module):
    def __init__(self, task_name, d_model, c_out, seq_len, num_class, dropout=0.1):
        super().__init__()
        self.task_name = task_name
        self.seq_len = seq_len
        self.num_class = num_class
        self.act = F.gelu
        self.dropout = nn.Dropout(dropout)
        if task_name in ("imputation", "anomaly_detection"):
            self.projection = nn.Linear(d_model, c_out, bias=True)
        elif task_name == "classification":
            self.projection = nn.Linear(d_model * seq_len, num_class)
        else:
            self.projection = None

    def forecast(self, seasonal_part, trend_part):
        return (seasonal_part + trend_part)[:, -self.pred_len:, :]

    def imputation(self, enc_out):
        return self.projection(enc_out)

    def anomaly_detection(self, enc_out):
        return self.projection(enc_out)

    def classification(self, enc_out, x_mark_enc):
        output = self.act(enc_out)
        output = self.dropout(output)
        if x_mark_enc is None:
            raise ValueError("Classification requires x_mark_enc for padding masking.")
        output = output * x_mark_enc.unsqueeze(-1)
        output = output.reshape(output.shape[0], -1)
        return self.projection(output)

    def forward(self, input_data, x_mark_enc=None):
        if self.task_name in ("long_term_forecast", "short_term_forecast"):
            seasonal_part, trend_part = input_data
            return self.forecast(seasonal_part, trend_part)
        if self.task_name == "imputation":
            return self.imputation(input_data)
        if self.task_name == "anomaly_detection":
            return self.anomaly_detection(input_data)
        if self.task_name == "classification":
            return self.classification(input_data, x_mark_enc)
        raise ValueError("Unsupported task_name: {}".format(self.task_name))
