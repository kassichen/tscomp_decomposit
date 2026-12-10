import torch
import torch.nn as nn


class output_projection(nn.Module):
    """逐通道全连接：把隐层 (B*C, 1, hidden) 映射到 (B*C, H) 预测。"""

    def __init__(self, configs):
        super().__init__()
        hidden = getattr(configs, 'hidden', 32)
        pred_len = getattr(configs, 'pred_len', 24)
        self.fc2 = nn.Linear(hidden, pred_len)

    def forward(self, x):
        # x: (B*C, 1, hidden) -> (B*C, H)
        return self.fc2(x).squeeze(1)
