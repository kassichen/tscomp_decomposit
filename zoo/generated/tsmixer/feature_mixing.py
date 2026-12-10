import torch
import torch.nn as nn
import torch.nn.functional as F


class feature_mixing(nn.Module):
    def __init__(self, configs):
        super().__init__()
        self.feat_fc1 = nn.Linear(configs.enc_in, configs.hidden)
        self.feat_fc2 = nn.Linear(configs.hidden, configs.enc_in)

    def forward(self, x):
        # x: (B, L, C)
        f = x + self.feat_fc2(F.gelu(self.feat_fc1(x)))
        return f
