import torch
import torch.nn as nn


class Preprocessing(nn.Module):
    """Task-conditioned preprocessing slot for Informer."""

    def forward(self, x_enc, task_name):
        if task_name != 'short_term_forecast':
            return x_enc, None, None

        mean_enc = x_enc.mean(dim=1, keepdim=True).detach()
        normalized = x_enc - mean_enc
        std_enc = torch.sqrt(
            torch.var(normalized, dim=1, keepdim=True, unbiased=False) + 1e-5
        ).detach()
        normalized = normalized / std_enc
        return normalized, mean_enc, std_enc
