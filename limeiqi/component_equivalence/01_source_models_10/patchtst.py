"""
PatchTST Backbone for TSGym Agent Dev

Migrated from: knowledge_base/methods/backbone/transformer/PatchTST
Reference Paper: A Time Series is Worth 64 Words: Long-term Forecasting with Transformers (ICLR 2023)

Key features:
- Patch-based processing: divides time series into patches
- Channel-independent processing
- RevIN (Reversible Instance Normalization)
- Standard transformer encoder with patch tokens
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple, Dict, Any
import math



class Transpose(nn.Module):
    """Transpose dimensions."""
    def __init__(self, dim1: int, dim2: int):
        super().__init__()
        self.dim1 = dim1
        self.dim2 = dim2

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.transpose(self.dim1, self.dim2)


class RevIN(nn.Module):
    """Reversible Instance Normalization."""

    def __init__(self, num_features: int, eps: float = 1e-5, affine: bool = True, subtract_last: bool = False):
        super().__init__()
        self.num_features = num_features
        self.eps = eps
        self.affine = affine
        self.subtract_last = subtract_last
        if self.affine:
            self._init_params()

    def forward(self, x: torch.Tensor, mode: str = 'norm') -> torch.Tensor:
        if mode == 'norm':
            self._get_statistics(x)
            x = self._normalize(x)
        elif mode == 'denorm':
            x = self._denormalize(x)
        else:
            raise NotImplementedError
        return x

    def _init_params(self):
        self.affine_weight = nn.Parameter(torch.ones(self.num_features))
        self.affine_bias = nn.Parameter(torch.zeros(self.num_features))

    def _get_statistics(self, x: torch.Tensor):
        if self.subtract_last:
            self.last = x[:, -1, :].unsqueeze(1)
        else:
            self.mean = torch.mean(x, dim=1, keepdim=True).detach()
        self.std = torch.sqrt(torch.var(x, dim=1, keepdim=True, unbiased=False) + self.eps).detach()

    def _normalize(self, x: torch.Tensor) -> torch.Tensor:
        if self.subtract_last:
            x = x - self.last
        else:
            x = x - self.mean
        x = x / self.std
        if self.affine:
            x = x * self.affine_weight + self.affine_bias
        return x

    def _denormalize(self, x: torch.Tensor) -> torch.Tensor:
        if self.affine:
            x = (x - self.affine_bias) / self.affine_weight
        x = x * self.std
        if self.subtract_last:
            x = x + self.last
        else:
            x = x + self.mean
        return x


class PatchEmbedding(nn.Module):
    """Patch embedding for time series."""

    def __init__(
        self,
        patch_len: int,
        stride: int,
        d_model: int,
        padding: bool = True,
    ):
        super().__init__()
        self.patch_len = patch_len
        self.stride = stride
        self.padding_patch = padding
        self.value_embedding = nn.Linear(patch_len, d_model)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, int]:
        """
        Args:
            x: (B, n_vars, seq_len)
        Returns:
            (B, n_vars, patch_num, d_model), patch_num
        """
        B, n_vars, seq_len = x.shape

        # Padding if needed
        if self.padding_patch:
            pad_len = self.patch_len - self.stride
            if pad_len > 0:
                x = F.pad(x, (0, pad_len), mode='replicate')

        # Create patches using unfold
        patch_num = (x.shape[-1] - self.patch_len) // self.stride + 1
        x = x.unfold(dimension=-1, size=self.patch_len, step=self.stride)  # (B, n_vars, patch_num, patch_len)

        # Project to d_model
        x = self.value_embedding(x)  # (B, n_vars, patch_num, d_model)

        return x, patch_num


class PositionalEncoding(nn.Module):
    """Learnable positional encoding."""

    def __init__(self, d_model: int, max_len: int = 500):
        super().__init__()
        self.pe = nn.Parameter(torch.randn(1, max_len, d_model) * 0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, L, d_model)"""
        return x + self.pe[:, :x.shape[1], :]


class FlattenHead(nn.Module):
    """Head for prediction from flattened patches."""

    def __init__(
        self,
        d_model: int,
        patch_num: int,
        pred_len: int,
        n_vars: int,
        head_dropout: float = 0.0,
        individual: bool = False,
    ):
        super().__init__()
        self.individual = individual
        self.n_vars = n_vars

        if individual:
            self.linears = nn.ModuleList([
                nn.Linear(d_model * patch_num, pred_len)
                for _ in range(n_vars)
            ])
            self.dropouts = nn.ModuleList([
                nn.Dropout(head_dropout)
                for _ in range(n_vars)
            ])
        else:
            self.linear = nn.Linear(d_model * patch_num, pred_len)
            self.dropout = nn.Dropout(head_dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, n_vars, patch_num, d_model)
        Returns:
            (B, n_vars, pred_len)
        """
        B = x.shape[0]

        if self.individual:
            x_out = []
            for i in range(self.n_vars):
                z = x[:, i, :, :].reshape(B, -1)  # flatten patches
                z = self.linears[i](z)
                z = self.dropouts[i](z)
                x_out.append(z)
            x = torch.stack(x_out, dim=1)  # (B, n_vars, pred_len)
        else:
            x = x.reshape(B, self.n_vars, -1)  # (B, n_vars, patch_num * d_model)
            x = self.linear(x)
            x = self.dropout(x)

        return x


class EncoderLayer(nn.Module):
    """Transformer encoder layer."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: int,
        dropout: float = 0.1,
        activation: str = "gelu",
    ):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

        self.ff = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU() if activation == "gelu" else nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor, attn_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        # Self-attention
        new_x, _ = self.self_attn(x, x, x, attn_mask=attn_mask)
        x = x + self.dropout(new_x)
        x = self.norm1(x)

        # Feed-forward
        x = x + self.ff(x)
        x = self.norm2(x)

        return x


class PatchTSTBackbone(nn.Module):
    """
    PatchTST Backbone for Time Series Forecasting.

    PatchTST divides time series into patches and processes them
    with a transformer encoder, achieving excellent performance
    with efficient computation.

    Key features:
    - Patch-based processing
    - Channel-independent (separate processing per variate)
    - RevIN normalization
    - Standard transformer encoder

    Args:
        seq_len: Input sequence length
        pred_len: Prediction length
        d_model: Model dimension
        enc_in: Number of input channels
        n_heads: Number of attention heads
        d_ff: Feed-forward dimension
        e_layers: Number of encoder layers
        patch_len: Length of each patch
        stride: Stride between patches
        revin: Whether to use RevIN
        individual: Whether to use individual heads per channel
        dropout: Dropout rate
        activation: Activation function
    """

    @classmethod
    def get_required_params(cls) -> Dict[str, Any]:
        """Declare PatchTST-specific parameters."""
        return {
            'patch_len': 16,
            'stride': 8,
            'revin': True,
            'individual': False,
            # Override COMMON_PARAMS defaults
            'd_model': 256,  # hidden_size
            'n_heads': 1,
            'e_layers': 1,  # num_layers
            'd_ff': 1024,  # intermediate_size
        }

    def _build(self):
        """Build the PatchTST network."""
        # RevIN
        if self.revin:
            self.revin_layer = RevIN(self.enc_in, affine=True, subtract_last=False)

        # Input projection: d_model -> enc_in (channel dimension)
        self.input_proj = nn.Linear(self.d_model, self.enc_in)

        # Patch embedding
        self.patch_embedding = PatchEmbedding(
            patch_len=self.patch_len,
            stride=self.stride,
            d_model=self.d_model,
            padding=True,
        )

        # Positional encoding
        max_patch_num = self.seq_len // self.stride + 1
        self.pos_encoding = PositionalEncoding(self.d_model, max_patch_num)

        # Encoder layers
        self.encoder_layers = nn.ModuleList([
            EncoderLayer(
                d_model=self.d_model,
                n_heads=self.n_heads,
                d_ff=self.d_ff,
                dropout=self.dropout,
                activation=self.activation,
            )
            for _ in range(self.e_layers)
        ])

        # Output head (will be created dynamically)
        self.head_dropout = self.dropout
        self.head = None

    def forward(
        self,
        x: torch.Tensor,
        attn_mask: Optional[torch.Tensor] = None,
        tau: Optional[torch.Tensor] = None,
        delta: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, None]:
        """
        Forward pass.

        Args:
            x: Input tensor (B, L, d_model)
            attn_mask: Attention mask (optional)
            tau: Not used
            delta: Not used

        Returns:
            output: Output tensor (B, pred_len, enc_in)
            None: No attention weights
        """
        B, L, D = x.shape

        # Project to enc_in channels: (B, L, d_model) -> (B, L, enc_in)
        x = self.input_proj(x)

        # Apply RevIN: (B, L, enc_in) -> (B, L, enc_in)
        if self.revin:
            x = self.revin_layer(x, mode='norm')

        # Transpose for patching: (B, L, enc_in) -> (B, enc_in, L)
        x = x.permute(0, 2, 1)

        # Create patches: (B, enc_in, L) -> (B, enc_in, patch_num, d_model)
        x, patch_num = self.patch_embedding(x)

        # Reshape for encoder: (B * enc_in, patch_num, d_model)
        n_vars = x.shape[1]
        x = x.reshape(B * n_vars, patch_num, self.d_model)

        # Add positional encoding
        x = self.pos_encoding(x)

        # Encode with transformer
        for layer in self.encoder_layers:
            x = layer(x, attn_mask=attn_mask)

        # Reshape back: (B * enc_in, patch_num, d_model) -> (B, enc_in, patch_num, d_model)
        x = x.reshape(B, n_vars, patch_num, self.d_model)

        # Create head if needed
        if self.head is None or self.head.linear.in_features != self.d_model * patch_num:
            self.head = FlattenHead(
                d_model=self.d_model,
                patch_num=patch_num,
                pred_len=self.pred_len,
                n_vars=self.enc_in,
                head_dropout=self.head_dropout,
                individual=self.individual,
            ).to(x.device)

        # Predict: (B, enc_in, patch_num, d_model) -> (B, enc_in, pred_len)
        x = self.head(x)

        # Transpose back: (B, enc_in, pred_len) -> (B, pred_len, enc_in)
        x = x.permute(0, 2, 1)

        # Apply inverse RevIN
        if self.revin:
            x = self.revin_layer(x, mode='denorm')

        return x, None