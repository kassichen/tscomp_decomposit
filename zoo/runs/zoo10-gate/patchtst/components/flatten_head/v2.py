import torch
import torch.nn as nn


class flatten_head(nn.Module):
    """PatchTST FlattenHead.

    Input:  (B*C, Np, d)  -- patch_num first, then d_model
    Output: (B*C, H)      -- H = pred_len

    Flattens the last two dims in order (Np, d) -> Np*d, then linear + dropout.
    Linear layer is stored under submodule `head` so state_dict keys are
    `head.linear.weight` / `head.linear.bias`.
    """

    def __init__(self, configs):
        super().__init__()
        self.patch_len = getattr(configs, 'patch_len', 16)
        self.stride = getattr(configs, 'stride', 8)
        self.patch_num = int((configs.seq_len - self.patch_len) / self.stride + 2)
        self.head_nf = configs.d_model * self.patch_num
        self.target_window = configs.pred_len
        self.head_dropout = getattr(configs, 'dropout', 0.0)

        # submodule named `head` containing `linear` -> keys head.linear.weight/bias
        self.head = nn.Module()
        self.head.linear = nn.Linear(self.head_nf, self.target_window)
        self.dropout = nn.Dropout(self.head_dropout)

    def forward(self, x):
        # x: [B*C, Np, d] -> flatten last two dims in (Np, d) order
        x = x.flatten(start_dim=-2)
        x = self.head.linear(x)
        x = self.dropout(x)
        return x
