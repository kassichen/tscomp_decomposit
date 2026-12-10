import torch
import torch.nn as nn


class flatten_head(nn.Module):
    """PatchTST FlattenHead: (B*C, d_model, patch_num) -> (B*C, H).

    Flattens the last two dims (d_model, patch_num) in row-major order
    (matching nn.Flatten(start_dim=-2)), applies a Linear projection to the
    target window length, then dropout.
    """

    def __init__(self, configs):
        super().__init__()
        self.patch_len = getattr(configs, 'patch_len', 16)
        self.stride = getattr(configs, 'stride', 8)
        self.seq_len = configs.seq_len
        self.d_model = configs.d_model
        self.patch_num = int((self.seq_len - self.patch_len) / self.stride + 2)

        task_name = getattr(configs, 'task_name', 'long_term_forecast')
        if task_name in ('long_term_forecast', 'short_term_forecast'):
            self.target_window = configs.pred_len
        else:
            self.target_window = configs.seq_len

        self.head_nf = self.d_model * self.patch_num
        self.head_dropout = getattr(configs, 'dropout', 0.0)

        self.head = nn.Module()
        self.head.linear = nn.Linear(self.head_nf, self.target_window)
        self.head.dropout = nn.Dropout(self.head_dropout)

    def forward(self, x):
        # x: [B*C, d_model, patch_num]
        x = x.flatten(start_dim=-2)
        x = self.head.linear(x)
        x = self.head.dropout(x)
        return x
