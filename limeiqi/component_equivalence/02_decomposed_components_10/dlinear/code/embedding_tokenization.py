import torch
import torch.nn as nn


class EmbeddingTokenization(nn.Module):
    """Project each input time point from d_model features to enc_in channels."""

    def __init__(self, d_model: int, enc_in: int):
        super().__init__()
        self.d_model = d_model
        self.enc_in = enc_in
        self.input_proj = nn.Linear(self.d_model, self.enc_in)

    def forward(
        self,
        x: torch.Tensor,
        attn_mask: torch.Tensor = None,
        tau: torch.Tensor = None,
        delta: torch.Tensor = None,
    ) -> torch.Tensor:
        del attn_mask, tau, delta
        if x.ndim != 3:
            raise ValueError(f"Expected x with shape [B, L, d_model], got {tuple(x.shape)}")
        if x.shape[-1] != self.d_model:
            raise ValueError(
                f"Expected final dimension {self.d_model}, got {x.shape[-1]}"
            )
        return self.input_proj(x)
