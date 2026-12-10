import torch
import torch.nn as nn


class channel_independent_linear(nn.Module):
    """通道独立线性头：对时间维做线性映射，所有通道共享同一线性层。

    输入形状 (B*C, L) -> 输出形状 (B*C, H)。
    内部参数命名与形状对齐原模型：linear.weight (pred_len, seq_len)、linear.bias (pred_len,)。
    """

    def __init__(self, configs):
        super().__init__()
        self.linear = nn.Linear(configs.seq_len, configs.pred_len)

    def forward(self, x):
        # x: (B*C, L) -> (B*C, H)
        return self.linear(x)
