import torch
import torch.nn as nn


class linear_head(nn.Module):
    """线性头：将 GRU 最后一步隐状态映射为预测长度。

    输入: (B*C, 32) -> 输出: (B*C, H)
    其中 32 为 hidden 维度，H 为 pred_len。
    """

    def __init__(self, configs):
        super().__init__()
        self.n_vars = configs.enc_in
        self.hidden = configs.hidden
        self.pred_len = configs.pred_len
        self.head = nn.Linear(self.hidden, self.pred_len)

    def forward(self, x):
        assert x.dim() == 2, f"linear_head 期望 2D 输入 (B*C, hidden)，实际 {tuple(x.shape)}"
        assert x.shape[-1] == self.hidden, (
            f"linear_head 输入最后一维应为 {self.hidden}，实际 {x.shape[-1]}"
        )
        y = self.head(x)                                      # (B*C, H)
        return y
