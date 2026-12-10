import torch
import torch.nn as nn
import torch.nn.functional as F


class input_projection(nn.Module):
    def __init__(self, configs):
        super().__init__()
        self.fc1 = nn.Linear(configs.seq_len, configs.hidden)

    def forward(self, x):
        # x: (B*C, L) -> (B*C, d)
        return F.gelu(self.fc1(x))
