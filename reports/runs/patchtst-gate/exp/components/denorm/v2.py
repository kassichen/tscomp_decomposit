import torch
import torch.nn as nn


class denorm(nn.Module):
    """De-normalization head for PatchTST.

    Restores the scale of the prediction using the mean/std statistics
    computed from the input window (Non-stationary Transformer style).

    The statistics are produced by the upstream normalization step and are
    handed over through the instance attributes ``self.means`` / ``self.stdev``
    (set via ``set_stats`` or by direct assignment).  They are also registered
    as buffers so that they participate in ``state_dict`` round-trips when the
    upstream component chooses to persist them.

    Supported statistics shapes:
        - [B, 1, C]  (per-batch, per-channel, constant over time)
        - [B, C]     (per-batch, per-channel)
        - [B, H, C]  (per-batch, per-timestep, per-channel)
    """

    def __init__(self, configs):
        super(denorm, self).__init__()
        self.task_name = getattr(configs, 'task_name', 'long_term_forecast')
        self.seq_len = getattr(configs, 'seq_len', None)
        self.pred_len = getattr(configs, 'pred_len', None)
        self.enc_in = getattr(configs, 'enc_in', None)

        # Statistics buffers (persist across state_dict save/load).
        # Registered as buffers so they appear in state_dict when populated.
        self.register_buffer('means', None, persistent=True)
        self.register_buffer('stdev', None, persistent=True)

    def set_stats(self, means, stdev):
        """Explicit hand-over interface for the upstream normalization step."""
        self.means = means
        self.stdev = stdev

    def _align_stats(self, stat, target_len, target_channels, name):
        """Broadcast a statistic tensor to [B, target_len, C]."""
        if stat is None:
            return None
        if stat.dim() == 2:
            # [B, C] -> [B, 1, C]
            stat = stat.unsqueeze(1)
        if stat.dim() != 3:
            raise ValueError(
                "%s must have 2 or 3 dims, got shape %s" % (name, tuple(stat.shape)))

        b, h, c = stat.shape
        if target_channels is not None and c != target_channels:
            raise ValueError(
                "%s channel dim (%d) does not match input channel dim (%d)"
                % (name, c, target_channels))

        if h == 1:
            stat = stat.expand(b, target_len, c)
        elif h != target_len:
            raise ValueError(
                "%s time dim (%d) is neither 1 nor target_len (%d)"
                % (name, h, target_len))
        return stat

    def forward(self, x):
        # x: [B, H, C]
        if x.dim() != 3:
            raise ValueError("denorm expects a 3D tensor [B, H, C], got %s"
                             % (tuple(x.shape),))

        means = self.means
        stdev = self.stdev
        if means is None or stdev is None:
            # No statistics available: pass through unchanged.
            return x

        b, h, c = x.shape
        means = self._align_stats(means, h, c, 'means')
        stdev = self._align_stats(stdev, h, c, 'stdev')

        out = x * stdev
        out = out + means
        return out
