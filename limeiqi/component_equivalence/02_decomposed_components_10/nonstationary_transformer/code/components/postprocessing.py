import torch
import torch.nn as nn
import torch.nn.functional as F


class Postprocessing(nn.Module):
    """Task-specific output heads, denormalization, masking and output reshaping."""

    def __init__(self, d_model, seq_len, c_out, num_class, dropout, task_name):
        super().__init__()
        self.task_name = task_name
        self.projection = None
        self.act = None
        self.dropout = None

        if task_name == 'imputation' or task_name == 'anomaly_detection':
            self.projection = nn.Linear(d_model, c_out, bias=True)
        elif task_name == 'classification':
            self.act = F.gelu
            self.dropout = nn.Dropout(dropout)
            self.projection = nn.Linear(d_model * seq_len, num_class)

    def forward(self, enc_out=None, dec_out=None, mean_enc=None, std_enc=None, x_mark_enc=None):
        if self.task_name in ('long_term_forecast', 'short_term_forecast'):
            if dec_out is None or mean_enc is None or std_enc is None:
                raise ValueError('forecast requires dec_out, mean_enc and std_enc')
            output = dec_out * std_enc + mean_enc
            return output[:, -self.pred_len:, :]

        if self.task_name in ('imputation', 'anomaly_detection'):
            if enc_out is None or mean_enc is None or std_enc is None:
                raise ValueError('encoder output and normalization statistics are required')
            output = self.projection(enc_out)
            output = output * std_enc + mean_enc
            return output

        if self.task_name == 'classification':
            if enc_out is None or x_mark_enc is None:
                raise ValueError('classification requires enc_out and x_mark_enc')
            output = self.act(enc_out)
            output = self.dropout(output)
            output = output * x_mark_enc.unsqueeze(-1)
            output = output.reshape(output.shape[0], -1)
            return self.projection(output)

        raise ValueError('unsupported task_name: {}'.format(self.task_name))

    def set_forecast_length(self, pred_len):
        self.pred_len = pred_len
