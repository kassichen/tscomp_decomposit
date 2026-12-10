import torch
import torch.nn as nn


class input_projection(nn.Module):
    def __init__(self, configs):
        super().__init__()
        self.embed = nn.Linear(configs.enc_in, configs.d_model)

    def forward(self, x):
        return self.embed(x)
