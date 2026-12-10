import torch
import torch.nn as nn


class flatten_head(nn.Module):
    """FlattenHead: (B*C, d_model, patch_num) -> (B*C, pred_len).

    Flattens the last two dims (d_model, patch_num) in the same order as the
    official ``nn.Flatten(start_dim=-2)``, then applies Linear + Dropout.
    """

    def __init__(self, configs):
        super().__init__()
        self.d_model = int(configs.d_model)
        self.patch_len = int(getattr(configs, 'patch_len', 16))
        self.stride = int(getattr(configs, 'stride', 8))
        self.seq_len = int(configs.seq_len)
        self.pred_len = int(configs.pred_len)
        self.patch_num = int((self.seq_len - self.patch_len) / self.stride + 2)
        self.head_nf = self.d_model * self.patch_num
        self.dropout_p = float(getattr(configs, 'dropout', 0.0))

        # Named to match original state_dict keys: head.linear.weight / head.linear.bias
        self.head = nn.Module()
        self.head.linear = nn.Linear(self.head_nf, self.pred_len)
        self.head.dropout = nn.Dropout(self.dropout_p)

    def forward(self, x):
        # x: (B*C, d_model, patch_num)
        x = x.flatten(start_dim=-2)          # (B*C, d_model * patch_num)
        x = self.head.linear(x)              # (B*C, pred_len)
        x = self.head.dropout(x)
        return x
