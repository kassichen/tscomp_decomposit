import torch
import torch.nn as nn


class seasonal_linear_head(nn.Module):
    """(B*C, L) -> (B*C, H)：季节分量按通道共享权重的线性预测头。"""

    def __init__(self, configs):
        super().__init__()
        self.linear_seasonal = nn.Linear(configs.seq_len, configs.pred_len)

    def forward(self, x):
        return self.linear_seasonal(x)
