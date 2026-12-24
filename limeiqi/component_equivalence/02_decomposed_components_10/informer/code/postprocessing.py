import torch
import torch.nn as nn
import torch.nn.functional as F


class Postprocessing(nn.Module):
    """Task-specific output head and output-side transformations."""

    def __init__(self, configs):
        super().__init__()
        self.task_name = configs.task_name
        self.pred_len = configs.pred_len
        self.projection = None
        self.act = None
        self.dropout = None

        if configs.task_name == 'imputation':
            self.projection = nn.Linear(configs.d_model, configs.c_out, bias=True)
        elif configs.task_name == 'anomaly_detection':
            self.projection = nn.Linear(configs.d_model, configs.c_out, bias=True)
        elif configs.task_name == 'classification':
            self.act = F.gelu
            self.dropout = nn.Dropout(configs.dropout)
            self.projection = nn.Linear(
                configs.d_model * configs.seq_len, configs.num_class
            )

    def forward(
        self,
        task_name,
        encoder_output=None,
        decoder_output=None,
        x_mark_enc=None,
        mean_enc=None,
        std_enc=None,
    ):
        if task_name in ('long_term_forecast', 'short_term_forecast'):
            if decoder_output is None:
                raise ValueError('Forecast tasks require decoder_output')
            output = decoder_output
            if task_name == 'short_term_forecast':
                if mean_enc is None or std_enc is None:
                    raise ValueError(
                        'short_term_forecast requires mean_enc and std_enc'
                    )
                output = output * std_enc + mean_enc
            return output[:, -self.pred_len:, :]

        if task_name in ('imputation', 'anomaly_detection'):
            if encoder_output is None:
                raise ValueError('Encoder output is required for this task')
            return self.projection(encoder_output)

        if task_name == 'classification':
            if encoder_output is None or x_mark_enc is None:
                raise ValueError(
                    'Classification requires encoder_output and x_mark_enc'
                )
            output = self.act(encoder_output)
            output = self.dropout(output)
            output = output * x_mark_enc.unsqueeze(-1)
            output = output.reshape(output.shape[0], -1)
            return self.projection(output)

        return None
