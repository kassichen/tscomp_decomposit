import torch.nn as nn
from collections import OrderedDict


class flatten_head(nn.Module):
    def __init__(self, configs):
        super().__init__()
        d_model = getattr(configs, 'd_model', None)
        seq_len = getattr(configs, 'seq_len', None)
        patch_len = getattr(configs, 'patch_len', 16)
        stride = getattr(configs, 'stride', 8)
        pred_len = getattr(configs, 'pred_len', 96)
        dropout = getattr(configs, 'dropout', 0.0)

        if d_model is not None and seq_len is not None:
            nf = d_model * int((seq_len - patch_len) / stride + 2)
        else:
            nf = 1536  # expected in_features for supplied weights
        target_window = pred_len if pred_len is not None else 96

        self.head = nn.Sequential(OrderedDict([
            ('flatten', nn.Flatten(start_dim=-2)),
            ('linear', nn.Linear(nf, target_window)),
            ('dropout', nn.Dropout(dropout)),
        ]))

    def forward(self, x):
        # x: (B, C, N, d) where last two dims are flattened
        x = self.head(x)  # -> (B, C, H)
        x = x.permute(0, 2, 1)  # -> (B, H, C)
        return x
