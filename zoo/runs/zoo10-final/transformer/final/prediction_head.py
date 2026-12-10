import torch
import torch.nn as nn


class prediction_head(nn.Module):
    def __init__(self, configs):
        super().__init__()
        self.n_vars = configs.enc_in
        self.pred_len = configs.pred_len
        self.head = nn.Linear(configs.d_model, configs.pred_len * configs.enc_in)

    def forward(self, x):
        # x: (B, d) 最后时间步隐状态
        y = self.head(x)                              # (B, H*C)
        return y.reshape(x.shape[0], self.pred_len, self.n_vars)
