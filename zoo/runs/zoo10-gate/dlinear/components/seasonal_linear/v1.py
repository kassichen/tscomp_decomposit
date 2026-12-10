import torch
import torch.nn as nn


class seasonal_linear(nn.Module):
    """(B,L,C) -> (B,H,C)：季节分量沿时间维线性映射，通道共享权重。"""

    def __init__(self, configs):
        super().__init__()
        self.linear_seasonal = nn.Linear(configs.seq_len, configs.pred_len)
        self.seasonal_pred = None

    def forward(self, x):
        # x: (B, L, C)
        self.seasonal_pred = self.linear_seasonal(x.permute(0, 2, 1)).permute(0, 2, 1)
        return self.seasonal_pred
