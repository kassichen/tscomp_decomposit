import torch
import torch.nn as nn


class Preprocessing(nn.Module):
    '''Task-specific normalization for TIMEsNet.'''

    def __init__(self, task_name):
        super().__init__()
        self.task_name = task_name

    def forward(self, x_enc, mask=None):
        if self.task_name in ('long_term_forecast', 'short_term_forecast', 'anomaly_detection'):
            means = x_enc.mean(dim=1, keepdim=True).detach()
            x_enc = x_enc.sub(means)
            stdev = torch.sqrt(
                torch.var(x_enc, dim=1, keepdim=True, unbiased=False) + 1e-5
            )
            return x_enc.div(stdev), means, stdev

        if self.task_name == 'imputation':
            if mask is None:
                raise ValueError('mask is required for imputation')
            valid_count = torch.sum(mask == 1, dim=1).unsqueeze(1).clamp_min(1)
            # Preserve the source implementation: all x_enc values contribute
            # to the mean, while the variance uses the masked sequence.
            means = (torch.sum(x_enc, dim=1) / valid_count.squeeze(1)).unsqueeze(1).detach()
            x_enc = x_enc.sub(means)
            x_enc = x_enc.masked_fill(mask == 0, 0)
            stdev = torch.sqrt(
                torch.sum(x_enc * x_enc, dim=1) / valid_count.squeeze(1) + 1e-5
            ).unsqueeze(1).detach()
            return x_enc.div(stdev), means, stdev

        # Classification intentionally bypasses normalization.
        return x_enc, None, None
