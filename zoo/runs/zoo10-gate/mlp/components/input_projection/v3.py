import torch
import torch.nn as nn


class input_projection(nn.Module):
    def __init__(self, configs):
        super().__init__()
        self.seq_len = configs.seq_len
        self.hidden = getattr(configs, 'hidden', 32)
        self.fc1 = nn.Linear(self.seq_len, self.hidden)

    def forward(self, x):
        # 支持 (B*C, L) 或 (B, L, C) 两种输入
        if x.dim() == 2:
            h = x                          # (B*C, L)
        else:
            h = x.permute(0, 2, 1)         # (B, C, L)
            B, C, L = h.shape
            h = h.reshape(B * C, L)        # (B*C, L)
        h = self.fc1(h)                    # (B*C, hidden)
        return h.unsqueeze(1)              # (B*C, 1, hidden)
