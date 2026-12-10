import torch
import torch.nn as nn


class ChannelDependence(nn.Module):
    """
    Restore channel-independent predictions back to a channel-dimension tensor.

    Input : (B*C, H)  -- flattened batch/channel predictions
    Output: (B, H, C) -- batch, horizon, channels

    The number of channels C is taken from configs.enc_in (falling back to
    configs.c_out / configs.n_vars if needed).
    """

    def __init__(self, configs):
        super(ChannelDependence, self).__init__()
        self.n_vars = getattr(configs, 'enc_in', None)
        if self.n_vars is None:
            self.n_vars = getattr(configs, 'c_out', None)
        if self.n_vars is None:
            self.n_vars = getattr(configs, 'n_vars', None)
        if self.n_vars is None:
            raise ValueError(
                'ChannelDependence requires configs.enc_in (or c_out/n_vars) '
                'to know the number of channels.')
        self.n_vars = int(self.n_vars)

    def forward(self, x):
        # x: (B*C, H)
        if x.dim() != 2:
            raise ValueError(
                'ChannelDependence expects a 2D tensor (B*C, H), got shape {}'.format(tuple(x.shape)))
        n_vars = self.n_vars
        total = x.shape[0]
        if total % n_vars != 0:
            raise ValueError(
                'ChannelDependence: leading dim {} is not divisible by n_vars {}'.format(total, n_vars))
        batch = total // n_vars
        horizon = x.shape[1]
        # (B*C, H) -> (B, C, H) -> (B, H, C)
        out = x.reshape(batch, n_vars, horizon)
        out = out.permute(0, 2, 1)
        return out.contiguous()
