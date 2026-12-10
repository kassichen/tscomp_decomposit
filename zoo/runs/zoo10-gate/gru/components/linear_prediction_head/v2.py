import torch
import torch.nn as nn


class linear_prediction_head(nn.Module):
    """线性预测头：将末步隐状态 (B*C, hidden) 映射为 (B*C, pred_len)。"""

    def __init__(self, configs):
        super().__init__()
        self.n_vars = configs.enc_in
        self.head = nn.Linear(configs.hidden, configs.pred_len)

    def forward(self, x):
        # x: (B*C, hidden) -> (B*C, H)
        return self.head(x)
