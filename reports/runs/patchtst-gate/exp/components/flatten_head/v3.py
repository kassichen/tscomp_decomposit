import torch
import torch.nn as nn


class _Head(nn.Module):
    """Inner head holding flatten/linear/dropout, mirroring original FlattenHead."""

    def __init__(self, nf, target_window, head_dropout=0.0):
        super().__init__()
        self.flatten = nn.Flatten(start_dim=-2)
        self.linear = nn.Linear(nf, target_window)
        self.dropout = nn.Dropout(head_dropout)

    def forward(self, x):
        x = self.flatten(x)
        x = self.linear(x)
        x = self.dropout(x)
        return x


class flatten_head(nn.Module):
    """FlattenHead: flatten [d_model x patch_num] then linear to horizon H.

    Input:  (B*C, Np, d)  -> flatten last two dims -> (B*C, Np*d)
    Output: (B*C, H)

    Internal parameter names mirror the original model's `head.*` keys:
        head.linear.weight  (H, Np*d)
        head.linear.bias    (H,)
    """

    def __init__(self, configs):
        super().__init__()
        # Required configs
        d_model = configs.d_model
        seq_len = configs.seq_len
        pred_len = configs.pred_len
        dropout = getattr(configs, 'dropout', 0.0)

        # patch_len / stride: prefer explicit configs, fall back to PatchTST defaults
        patch_len = getattr(configs, 'patch_len', 16)
        stride = getattr(configs, 'stride', 8)

        # Number of patches (matches PatchTST head_nf computation)
        patch_num = int((seq_len - patch_len) / stride + 2)
        nf = d_model * patch_num

        self.n_vars = getattr(configs, 'enc_in', None)
        self.nf = nf
        self.patch_num = patch_num
        self.target_window = pred_len

        # Submodule named `head` so state_dict keys are head.linear.weight/bias
        self.head = _Head(nf, pred_len, head_dropout=dropout)

    def forward(self, x):
        # x: (B*C, Np, d)
        # Validate flattened feature dim against configured nf to fail fast on mismatch
        flat_dim = x.shape[-1] * x.shape[-2]
        if flat_dim != self.nf:
            raise ValueError(
                f"flatten_head: flattened input dim {flat_dim} (Np={x.shape[-2]}, d={x.shape[-1]}) "
                f"does not match configured nf={self.nf} (patch_num={self.patch_num}, d_model={self.nf // self.patch_num})"
            )
        return self.head(x)
