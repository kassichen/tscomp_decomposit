import torch
import torch.nn as nn
import torch.nn.functional as F


class input_projection(nn.Module):
    def __init__(self, configs):
        super().__init__()
        self.seq_len = configs.seq_len
        self.hidden = getattr(configs, 'hidden', 32)
        self.fc1 = nn.Linear(self.seq_len, self.hidden)

    def forward(self, x):
        # x: (B, L, C)
        h = x.permute(0, 2, 1)              # (B, C, L)
        h = F.gelu(self.fc1(h))             # (B, C, hidden)
        return h.permute(0, 2, 1)           # (B, hidden, C)
