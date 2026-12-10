import torch
import torch.nn as nn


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
        # Derive dimensions from configs
        d_model = configs.d_model
        patch_len = getattr(configs, 'patch_len', 16)
        stride = getattr(configs, 'stride', 8)
        seq_len = configs.seq_len
        dropout = getattr(configs, 'dropout', 0.0)

        # Number of patches (matches PatchTST head_nf computation)
        patch_num = int((seq_len - patch_len) / stride + 2)
        nf = d_model * patch_num

        # Target window depends on task
        task_name = getattr(configs, 'task_name', 'long_term_forecast')
        if task_name in ('long_term_forecast', 'short_term_forecast'):
            target_window = configs.pred_len
        elif task_name in ('imputation', 'anomaly_detection'):
            target_window = configs.seq_len
        else:
            # classification / fallback: use pred_len if available
            target_window = getattr(configs, 'pred_len', seq_len)

        self.n_vars = getattr(configs, 'enc_in', None)
        self.nf = nf
        self.target_window = target_window

        self.flatten = nn.Flatten(start_dim=-2)
        self.linear = nn.Linear(nf, target_window)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        # x: (B*C, Np, d)
        x = self.flatten(x)      # (B*C, Np*d)
        x = self.linear(x)       # (B*C, H)
        x = self.dropout(x)
        return x
