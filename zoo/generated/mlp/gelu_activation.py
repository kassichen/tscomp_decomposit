import torch
import torch.nn as nn
import torch.nn.functional as F


class gelu_activation(nn.Module):
    """GELU 非线性激活组件（无参数）。

    对输入张量逐元素施加 GELU 激活，形状保持不变。
    输入形状: (B*C, 1, 32) -> 输出形状: (B*C, 1, 32)
    """

    def __init__(self, configs):
        super().__init__()

    def forward(self, x):
        return F.gelu(x)
