import torch
import torch.nn as nn
import torch.nn.functional as F


class Postprocessing(nn.Module):
    '''Task-specific output heads and inverse normalization.'''

    def __init__(self, configs):
        super().__init__()
        self.task_name = configs.task_name
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.c_out = configs.c_out
        if self.task_name in ('long_term_forecast', 'short_term_forecast'):
            self.projection = nn.Linear(configs.d_model, configs.c_out, bias=True)
        elif self.task_name in ('imputation', 'anomaly_detection'):
            self.projection = nn.Linear(configs.d_model, configs.c_out, bias=True)
        elif self.task_name == 'classification':
            self.act = F.gelu
            self.dropout = nn.Dropout(configs.dropout)
            self.projection = nn.Linear(
                configs.d_model * configs.seq_len, configs.num_class
            )
        else:
            raise ValueError(f'Unsupported task_name: {self.task_name}')

    def _inverse_normalize(self, output, means, stdev):
        if means is None or stdev is None:
            raise ValueError('Inverse normalization requires means and stdev')
        output_channels = output.shape[-1]
        if output_channels != means.shape[-1]:
            raise ValueError(
                'Inverse normalization requires c_out to equal the number of variables'
            )
        output_length = output.shape[1]
        scale = stdev[:, 0, :].unsqueeze(1).repeat(1, output_length, 1)
        center = means[:, 0, :].unsqueeze(1).repeat(1, output_length, 1)
        return output.mul(scale).add(center)

    def forward(self, encoded, means=None, stdev=None, x_mark_enc=None):
        if self.task_name in ('long_term_forecast', 'short_term_forecast'):
            output = self.projection(encoded)
            output = self._inverse_normalize(output, means, stdev)
            return output[:, -self.pred_len:, :]

        if self.task_name in ('imputation', 'anomaly_detection'):
            output = self.projection(encoded)
            return self._inverse_normalize(output, means, stdev)

        if self.task_name == 'classification':
            if x_mark_enc is None:
                raise ValueError('x_mark_enc is required for classification')
            if encoded.shape[1] != self.seq_len:
                raise ValueError('Classification expects sequence length seq_len')
            output = self.act(encoded)
            output = self.dropout(output)
            output = output * x_mark_enc.unsqueeze(-1)
            output = output.reshape(output.shape[0], -1)
            return self.projection(output)

        raise ValueError(f'Unsupported task_name: {self.task_name}')
