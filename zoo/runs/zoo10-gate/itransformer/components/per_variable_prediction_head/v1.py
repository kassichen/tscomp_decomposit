import torch
import torch.nn as nn


class per_variable_prediction_head(nn.Module):
    """逐变量预测头：Linear(d_model -> pred_len)，对每个变量的 d 维表示映射为 H 步预测。

    输入: (B, C, d_model)
    输出: (B, C, pred_len)
    """

    def __init__(self, configs):
        super().__init__()
        self.head = nn.Linear(configs.d_model, configs.pred_len)

    def forward(self, x):
        # x: (B, C, d_model) -> (B, C, pred_len)
        return self.head(x)
