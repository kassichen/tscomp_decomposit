import torch
import torch.nn as nn


class linear_output_head(nn.Module):
    """对每个通道沿时间维做线性映射：输入 (B, C, L) -> 输出 (B, H, C)。"""

    def __init__(self, configs):
        super().__init__()
        self.head = nn.Linear(configs.seq_len, configs.pred_len)

    def forward(self, x):
        # x: (B, C, L)
        y = self.head(x)          # (B, C, H)
        return y.permute(0, 2, 1)  # (B, H, C)
