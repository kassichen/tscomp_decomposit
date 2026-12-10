import torch
import torch.nn as nn
import torch.nn.functional as F


class dilated_depthwise_conv2(nn.Module):
    def __init__(self, configs):
        super().__init__()
        c = configs.enc_in
        self.conv2 = nn.Conv1d(c, c, kernel_size=3, padding=1, dilation=1, groups=c)

    def forward(self, x):
        # x: (B, C, L)
        h = F.gelu(self.conv2(x))
        return h
