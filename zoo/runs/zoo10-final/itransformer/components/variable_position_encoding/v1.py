import torch
import torch.nn as nn


class variable_position_encoding(nn.Module):
    """可学习变量位置编码：按变量位置把 pos 加到嵌入上。

    输入: (B, C, d) -> 输出: (B, C, d)
    """

    def __init__(self, configs):
        super().__init__()
        self.pos = nn.Parameter(torch.randn(1, configs.enc_in, configs.d_model) * 0.02)

    def forward(self, x):
        return x + self.pos
