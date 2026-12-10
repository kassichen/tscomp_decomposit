import torch
import torch.nn as nn


class linear_seasonal(nn.Module):
    """季节分量线性预测头：(B*C, L) -> (B*C, H)。

    对每个通道独立地做 seq_len -> pred_len 的线性映射。
    """

    def __init__(self, configs):
        super().__init__()
        self.linear_seasonal = nn.Linear(configs.seq_len, configs.pred_len)

    def forward(self, x):
        # x: (B*C, L) 或 (B, L, C)
        if x.dim() == 3:
            b, l, c = x.shape
            x = x.permute(0, 2, 1).reshape(b * c, l)
            out = self.linear_seasonal(x)
            return out.reshape(b, c, -1).permute(0, 2, 1)
        return self.linear_seasonal(x)
