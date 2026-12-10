import torch
import torch.nn as nn


class channel_linear(nn.Module):
    """逐通道独立的时间维线性映射，跨通道共享权重。

    输入: (B*C, L) -> 输出: (B*C, H)
    内部参数与原模型 NLINEAR 的 linear 层一一对应。
    """

    def __init__(self, configs):
        super().__init__()
        self.linear = nn.Linear(configs.seq_len, configs.pred_len)

    def forward(self, x):
        # x: (B*C, L)
        return self.linear(x)
