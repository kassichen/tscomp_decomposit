import torch
import torch.nn as nn


class last_step_head(nn.Module):
    """取最后时刻隐状态，经线性层映射为 pred_len*enc_in 并 reshape 为 (B, pred_len, enc_in)。"""

    def __init__(self, configs):
        super().__init__()
        self.n_vars = configs.enc_in
        self.pred_len = configs.pred_len
        self.head = nn.Linear(configs.d_model, configs.pred_len * configs.enc_in)

    def forward(self, x):
        # x: (B, L, d) -> 取最后时刻 (B, d)
        y = self.head(x[:, -1, :])                    # (B, H*C)
        return y.reshape(x.shape[0], self.pred_len, self.n_vars)
