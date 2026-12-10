import torch
import torch.nn as nn


class channel_independent_gru_encoder(nn.Module):
    """逐通道独立的单层 GRU 编码器：输入 (B*C, L, 1)，输出最后隐状态 (B*C, 1, hidden)。"""

    def __init__(self, configs):
        super().__init__()
        self.n_vars = configs.enc_in
        self.hidden = configs.hidden
        self.gru = nn.GRU(input_size=1, hidden_size=configs.hidden,
                          num_layers=1, batch_first=True)

    def forward(self, x):
        # x: (B*C, L, 1)
        out, _ = self.gru(x)                    # (B*C, L, hidden)
        last = out[:, -1, :]                    # (B*C, hidden)
        return last.unsqueeze(1)                # (B*C, 1, hidden)
