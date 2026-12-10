import torch
import torch.nn as nn


class channel_restore(nn.Module):
    """将折入 batch 的通道维展开回 (B, H, C)。

    输入: (B*C, H) -> 输出: (B, H, C)
    无参数。
    """

    def __init__(self, configs):
        super().__init__()
        self.n_vars = configs.enc_in

    def forward(self, x):
        # x: (B*C, H)
        b_c, h = x.shape
        c = self.n_vars
        b = b_c // c
        y = x.reshape(b, c, h).permute(0, 2, 1)
        return y  # (B, H, C)
