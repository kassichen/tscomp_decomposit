import torch
import torch.nn as nn
import torch.nn.functional as F


class dilated_depthwise_conv1(nn.Module):
    def __init__(self, configs):
        super().__init__()
        c = configs.enc_in
        self.conv1 = nn.Conv1d(c, c, kernel_size=3, padding=2, dilation=2, groups=c)

    def forward(self, x):
        # x: (B, C, L) -> (B, C, L)
        h = F.gelu(self.conv1(x))
        return h
