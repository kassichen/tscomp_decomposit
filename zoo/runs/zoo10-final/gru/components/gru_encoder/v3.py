import torch
import torch.nn as nn


class gru_encoder(nn.Module):
    def __init__(self, configs):
        super().__init__()
        self.hidden = configs.hidden
        self.gru = nn.GRU(input_size=1, hidden_size=configs.hidden,
                          num_layers=1, batch_first=True)

    def forward(self, x):
        # x: (B*C, L, 1) -> 取最后一步隐状态 (B*C, hidden)
        out, _ = self.gru(x)
        return out[:, -1, :]  # (B*C, hidden)
