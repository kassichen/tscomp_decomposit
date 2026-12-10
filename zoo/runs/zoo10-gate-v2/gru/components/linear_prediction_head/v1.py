import torch
import torch.nn as nn


class linear_prediction_head(nn.Module):
    """线性预测头：将 GRU 最后一步隐状态映射为预测长度。

    输入: (B*C, hidden) -> 输出: (B, pred_len, C)
    """

    def __init__(self, configs):
        super().__init__()
        self.n_vars = configs.enc_in
        self.head = nn.Linear(configs.hidden, configs.pred_len)

    def forward(self, x):
        b = x.shape[0] // self.n_vars
        y = self.head(x)                                      # (B*C, H)
        y = y.reshape(b, self.n_vars, -1).permute(0, 2, 1)    # (B, H, C)
        return y
