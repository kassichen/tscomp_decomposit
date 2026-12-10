import torch
import torch.nn as nn


class linear_prediction_head(nn.Module):
    """线性预测头：将 GRU 最后一步隐状态映射为预测长度。

    输入: (B*C, hidden) -> 输出: (B*C, pred_len)
    形状变换（reshape/permute 回 (B, H, C)）由 glue 段负责。
    """

    def __init__(self, configs):
        super().__init__()
        self.n_vars = configs.enc_in
        self.head = nn.Linear(configs.hidden, configs.pred_len)

    def forward(self, x):
        return self.head(x)                                   # (B*C, H)
