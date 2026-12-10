import torch
import torch.nn as nn


class denorm(nn.Module):
    """De-normalization head for PatchTST.

    Restores the scale of the prediction using the mean/std statistics
    computed from the input window (Non-stationary Transformer style).

    The statistics are produced by the upstream normalization step and are
    handed over through the instance attributes ``self.means`` / ``self.stdev``
    (set via ``set_stats`` or by direct assignment).  They are stored as plain
    Python attributes (NOT registered buffers) so that this module contributes
    no keys to ``state_dict`` -- the component is parameter-free.

    Supported statistics shapes:
        - [B, 1, C]  (per-batch, per-channel, constant over time)
        - [B, C]     (per-batch, per-channel)
        - [B, L, C]  (per-batch, per-channel, per-time; L may differ from H)
    """

    def __init__(self, configs):
        super(denorm, self).__init__()
        # Component is parameter-free: no state_dict entries.
        self.means = None
        self.stdev = None

    def set_stats(self, means, stdev):
        """Explicit hand-over interface for the upstream normalization step."""
        self.means = means
        self.stdev = stdev

    def _align_stats(self, stat, target_len, target_channels, name):
        """Broadcast a statistic tensor to [B, target_len, C]."""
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
        elif h == target_len:
            pass
        else:
            # Common case: stats computed over seq_len but prediction is pred_len.
            # Use the last time step of the statistics (constant-per-channel
            # statistics are the norm for PatchTST).
            stat = stat[:, -1:, :].expand(b, target_len, c)
        return stat

    def forward(self, x):
        # x: [B, H, C]
        if x.dim() != 3:
            raise ValueError("denorm expects a 3D tensor [B, H, C], got %s"
                             % (tuple(x.shape),))

        means = self.means
        stdev = self.stdev
        if means is None or stdev is None:
            raise RuntimeError(
                "denorm: normalization statistics (means/stdev) have not been "
                "provided by the upstream normalization step. Call set_stats() "
                "before running the de-normalization head.")

        b, h, c = x.shape

        # Contract check: batch dims must agree.
        if means.shape[0] != b or stdev.shape[0] != b:
            raise ValueError(
                "denorm: batch dim mismatch between input (%d) and stats "
                "(means=%d, stdev=%d)" % (b, means.shape[0], stdev.shape[0]))

        means = self._align_stats(means, h, c, 'means')
        stdev = self._align_stats(stdev, h, c, 'stdev')

        # Guard against zero / negative std (would silently corrupt scale).
        if torch.any(stdev <= 0):
            raise ValueError("denorm: stdev must be strictly positive")

        out = x * stdev
        out = out + means
        return out
