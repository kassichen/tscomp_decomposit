import torch.nn as nn

class Postprocessing(nn.Module):
    def __init__(self, configs):
        super().__init__()
        self.head = nn.Linear(configs.seq_len, configs.pred_len)

    def forward(self, x):
        # x: (B, L, C)
        y = self.head(x.permute(0, 2, 1))             # (B, C, H)
        return y.permute(0, 2, 1)                    # (B, H, C)
