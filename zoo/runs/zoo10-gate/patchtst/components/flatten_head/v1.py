import torch
import torch.nn as nn


class FlattenHead(nn.Module):
    """PatchTST FlattenHead: (B*C, d_model, Np) -> (B*C, pred_len).

    Flattens the last two dims (d_model, patch_num) in the same order as
    nn.Flatten(start_dim=-2), then applies a linear projection and dropout.
    """

    def __init__(self, configs):
        super().__init__()
        self.patch_len = getattr(configs, 'patch_len', 16)
        self.stride = getattr(configs, 'stride', 8)
        self.patch_num = int((configs.seq_len - self.patch_len) / self.stride + 2)
        self.head_nf = configs.d_model * self.patch_num
        self.target_window = configs.pred_len
        self.head_dropout = getattr(configs, 'dropout', 0.0)

        self.flatten = nn.Flatten(start_dim=-2)
        self.linear = nn.Linear(self.head_nf, self.target_window)
        self.dropout = nn.Dropout(self.head_dropout)

    def forward(self, x):
        # x: [B*C, d_model, patch_num]
        x = self.flatten(x)
        x = self.linear(x)
        x = self.dropout(x)
        return x
