import torch
import torch.nn as nn


class input_projection(nn.Module):
    def __init__(self, configs):
        super().__init__()
        self.seq_len = configs.seq_len
        self.hidden = getattr(configs, 'hidden', 32)
        self.fc1 = nn.Linear(self.seq_len, self.hidden)

    def forward(self, x):
        # x: (B, L, C) -> (B, C, L) -> (B*C, L) -> (B*C, hidden) -> (B*C, 1, hidden)
        h = x.permute(0, 2, 1)              # (B, C, L)
        B, C, L = h.shape
        h = h.reshape(B * C, L)             # (B*C, L)
        h = self.fc1(h)                     # (B*C, hidden)
        return h.unsqueeze(1)               # (B*C, 1, hidden)
