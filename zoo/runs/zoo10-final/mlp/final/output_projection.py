import torch
import torch.nn as nn


class output_projection(nn.Module):
    def __init__(self, configs):
        super().__init__()
        self.fc2 = nn.Linear(configs.hidden, configs.pred_len)

    def forward(self, x):
        # x: (B*C, 1, hidden) -> (B*C, 1, pred_len)
        return self.fc2(x)
