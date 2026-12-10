import torch
import torch.nn as nn
import torch.nn.functional as F


class dilated_conv_block(nn.Module):
    def __init__(self, configs):
        super().__init__()
        c = configs.enc_in
        self.conv1 = nn.Conv1d(c, c, kernel_size=3, padding=2, dilation=2, groups=c)
        self.conv2 = nn.Conv1d(c, c, kernel_size=3, padding=1, dilation=1, groups=c)

    def forward(self, x):
        # x: (B, L, C)
        h = x.permute(0, 2, 1)                  # (B, C, L)
        h = F.gelu(self.conv1(h))
        h = F.gelu(self.conv2(h))
        return h.permute(0, 2, 1)               # (B, L, C)
