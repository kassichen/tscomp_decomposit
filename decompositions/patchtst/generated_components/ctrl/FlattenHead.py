import torch
import torch.nn as nn


class FlattenHead(nn.Module):
    """PatchTST FlattenHead (output_head slot).

    Input : (B, patch_num, d_model)
    Output: (B, pred_len)

    Matches the original PatchTST FlattenHead semantics:
      - transpose the last two axes so the flatten order is (d_model, patch_num)
      - flatten to (B, d_model * patch_num)
      - linear -> pred_len
      - dropout

    The linear input dimension is fixed at construction time from configs
    (d_model * patch_num), so all parameters are registered before the
    optimizer is built and no lazy init occurs.

    patch_num is derived from configs using the PatchTST patching convention
    (ReplicationPad1d((0, stride)) then unfold(patch_len, stride)):
        patch_num = (seq_len + stride - patch_len) // stride + 1
    """

    def __init__(self, configs):
        super().__init__()
        if not hasattr(configs, 'pred_len'):
            raise ValueError("FlattenHead requires configs.pred_len")
        if not hasattr(configs, 'd_model'):
            raise ValueError("FlattenHead requires configs.d_model")
        if not hasattr(configs, 'patch_len'):
            raise ValueError("FlattenHead requires configs.patch_len")
        if not hasattr(configs, 'stride'):
            raise ValueError("FlattenHead requires configs.stride")
        if not hasattr(configs, 'seq_len'):
            raise ValueError("FlattenHead requires configs.seq_len")

        self.n_vars = getattr(configs, 'enc_in', None)
        self.pred_len = int(configs.pred_len)
        self.d_model = int(configs.d_model)
        self.head_dropout = float(getattr(configs, 'head_dropout', 0.0))

        patch_len = int(configs.patch_len)
        stride = int(configs.stride)
        seq_len = int(configs.seq_len)

        # PatchTST: ReplicationPad1d((0, stride)) then unfold(patch_len, stride)
        self.patch_num = (seq_len + stride - patch_len) // stride + 1
        self.head_nf = self.d_model * self.patch_num

        self.flatten = nn.Flatten(start_dim=-2)
        self.linear = nn.Linear(self.head_nf, self.pred_len)
        self.dropout = nn.Dropout(self.head_dropout)

    def forward(self, x):
        # x: (B, patch_num, d_model)
        if x.dim() != 3:
            raise ValueError(
                f"FlattenHead expects input of shape (B, patch_num, d_model), "
                f"got {tuple(x.shape)}")
        patch_num, d_model = x.shape[-2], x.shape[-1]
        if d_model != self.d_model:
            raise ValueError(
                f"FlattenHead expected d_model={self.d_model}, got {d_model}")
        if patch_num != self.patch_num:
            raise ValueError(
                f"FlattenHead expected patch_num={self.patch_num} "
                f"(from configs), got {patch_num}")

        # Match original PatchTST flatten order: (d_model, patch_num)
        x = x.transpose(1, 2)          # (B, d_model, patch_num)
        x = self.flatten(x)            # (B, d_model * patch_num)
        x = self.linear(x)             # (B, pred_len)
        x = self.dropout(x)
        return x
