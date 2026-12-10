import torch
import torch.nn as nn


class denorm(nn.Module):
    """De-normalization head for PatchTST.

    Restores the scale of the prediction using the mean/std statistics
    computed from the input window (Non-stationary Transformer style).
    The statistics are stored on the instance by the normalization step
    (self.means / self.stdev) and consumed here.
    """

    def __init__(self, configs):
        super(denorm, self).__init__()
        self.task_name = getattr(configs, 'task_name', 'long_term_forecast')
        self.seq_len = getattr(configs, 'seq_len', None)
        self.pred_len = getattr(configs, 'pred_len', None)
        # statistics saved by the normalization component
        self.means = None
        self.stdev = None

    def forward(self, x):
        # x: [B, H, C]
        means = self.means
        stdev = self.stdev
        if means is None or stdev is None:
            return x

        # means/stdev may be [B, 1, C] or [B, C]; normalize to [B, 1, C]
        if means.dim() == 2:
            means = means.unsqueeze(1)
        if stdev.dim() == 2:
            stdev = stdev.unsqueeze(1)

        target_len = x.shape[1]
        means = means[:, 0, :].unsqueeze(1).repeat(1, target_len, 1)
        stdev = stdev[:, 0, :].unsqueeze(1).repeat(1, target_len, 1)

        out = x * stdev
        out = out + means
        return out
