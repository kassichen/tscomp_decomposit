"""Fixed-slot PatchTST components.

The implementation preserves the supplied PatchTSTBackbone semantics:
- external input is projected from d_model to enc_in;
- RevIN statistics are captured during preprocessing and reused during postprocessing;
- patch tokens are processed channel-independently;
- the decoder slot is a true parameter-free passthrough;
- the prediction head directly emits the complete prediction window.
"""

from dataclasses import dataclass
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class RevINState:
    mean: Optional[torch.Tensor] = None
    std: Optional[torch.Tensor] = None
    last: Optional[torch.Tensor] = None
    affine_weight: Optional[torch.Tensor] = None
    affine_bias: Optional[torch.Tensor] = None


@dataclass
class SlotEnvelope:
    """Tensor payload plus normalization state carried between fixed slots."""

    value: torch.Tensor
    state: RevINState


class PreprocessingSlot(nn.Module):
    """Input projection and forward RevIN normalization."""

    def __init__(
        self,
        d_model: int,
        enc_in: int,
        revin: bool = True,
        subtract_last: bool = False,
        eps: float = 1e-5,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.enc_in = enc_in
        self.revin = revin
        self.subtract_last = subtract_last
        self.eps = eps

        self.input_proj = nn.Linear(d_model, enc_in)
        self.revin_layer = nn.Identity()
        if revin:
            self.revin_layer = RevINAffine(enc_in, eps=eps)

    def forward(self, x: torch.Tensor) -> SlotEnvelope:
        if x.ndim != 3:
            raise ValueError(f"Expected x with shape (B, L, d_model), got {tuple(x.shape)}")
        if x.shape[-1] != self.d_model:
            raise ValueError(
                f"Expected final input dimension {self.d_model}, got {x.shape[-1]}"
            )

        projected = self.input_proj(x)
        state = RevINState()

        if not self.revin:
            return SlotEnvelope(projected, state)

        if self.subtract_last:
            state.last = projected[:, -1, :].unsqueeze(1)
            centered = projected - state.last
        else:
            state.mean = torch.mean(projected, dim=1, keepdim=True).detach()
            centered = projected - state.mean

        state.std = torch.sqrt(
            torch.var(projected, dim=1, keepdim=True, unbiased=False) + self.eps
        ).detach()
        normalized = centered / state.std

        if self.revin_layer.affine:
            normalized = (
                normalized * self.revin_layer.affine_weight
                + self.revin_layer.affine_bias
            )
            state.affine_weight = self.revin_layer.affine_weight
            state.affine_bias = self.revin_layer.affine_bias

        return SlotEnvelope(normalized, state)


class RevINAffine(nn.Module):
    """Owns the affine parameters used by forward and inverse RevIN."""

    def __init__(self, num_features: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.num_features = num_features
        self.eps = eps
        self.affine = True
        self.affine_weight = nn.Parameter(torch.ones(num_features))
        self.affine_bias = nn.Parameter(torch.zeros(num_features))


class EmbeddingTokenizationSlot(nn.Module):
    """Patch embedding followed by learnable positional encoding."""

    def __init__(
        self,
        patch_len: int,
        stride: int,
        d_model: int,
        seq_len: int,
        padding: bool = True,
    ) -> None:
        super().__init__()
        self.patch_len = patch_len
        self.stride = stride
        self.d_model = d_model
        self.padding_patch = padding

        self.patch_embedding = PatchEmbedding(
            patch_len=patch_len,
            stride=stride,
            d_model=d_model,
            padding=padding,
        )
        max_patch_num = seq_len // stride + 1
        self.pos_encoding = PositionalEncoding(d_model, max_len=max_patch_num)

    def forward(self, envelope: SlotEnvelope) -> SlotEnvelope:
        x = envelope.value
        if x.ndim != 3:
            raise ValueError(
                f"Expected normalized input (B, L, enc_in), got {tuple(x.shape)}"
            )

        # (B, L, enc_in) -> (B, enc_in, L)
        x = x.permute(0, 2, 1)
        x, patch_num = self.patch_embedding(x)

        batch_size, n_vars, _, _ = x.shape
        if patch_num > self.pos_encoding.pe.shape[1]:
            raise ValueError(
                f"Runtime patch_num={patch_num} exceeds positional encoding capacity "
                f"{self.pos_encoding.pe.shape[1]}"
            )

        # Channel-independent batch folding: (B, enc_in, P, D) -> (B*enc_in, P, D)
        x = x.reshape(batch_size * n_vars, patch_num, self.d_model)
        x = self.pos_encoding(x)
        return SlotEnvelope(x, envelope.state)


class PatchEmbedding(nn.Module):
    def __init__(
        self,
        patch_len: int,
        stride: int,
        d_model: int,
        padding: bool = True,
    ) -> None:
        super().__init__()
        self.patch_len = patch_len
        self.stride = stride
        self.padding_patch = padding
        self.value_embedding = nn.Linear(patch_len, d_model)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, int]:
        if x.ndim != 3:
            raise ValueError(f"Expected (B, n_vars, seq_len), got {tuple(x.shape)}")
        if self.patch_len <= 0 or self.stride <= 0:
            raise ValueError("patch_len and stride must be positive")

        if self.padding_patch:
            pad_len = self.patch_len - self.stride
            if pad_len > 0:
                x = F.pad(x, (0, pad_len), mode="replicate")

        effective_length = x.shape[-1]
        if effective_length < self.patch_len:
            raise ValueError(
                f"Padded sequence length {effective_length} is shorter than "
                f"patch_len {self.patch_len}"
            )

        patch_num = (effective_length - self.patch_len) // self.stride + 1
        x = x.unfold(
            dimension=-1,
            size=self.patch_len,
            step=self.stride,
        )
        x = self.value_embedding(x)
        return x, patch_num


class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 500) -> None:
        super().__init__()
        self.pe = nn.Parameter(torch.randn(1, max_len, d_model) * 0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[1] > self.pe.shape[1]:
            raise ValueError(
                f"Token length {x.shape[1]} exceeds positional encoding capacity "
                f"{self.pe.shape[1]}"
            )
        return x + self.pe[:, : x.shape[1], :]


class EncoderSlot(nn.Module):
    """Channel-independent Transformer encoder."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: int,
        e_layers: int,
        dropout: float = 0.1,
        activation: str = "gelu",
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.encoder_layers = nn.ModuleList(
            [
                EncoderLayer(
                    d_model=d_model,
                    n_heads=n_heads,
                    d_ff=d_ff,
                    dropout=dropout,
                    activation=activation,
                )
                for _ in range(e_layers)
            ]
        )

    def forward(
        self,
        envelope: SlotEnvelope,
        attn_mask: Optional[torch.Tensor] = None,
    ) -> SlotEnvelope:
        x = envelope.value
        if x.ndim != 3:
            raise ValueError(f"Expected tokens (N, P, D), got {tuple(x.shape)}")

        for layer in self.encoder_layers:
            x = layer(x, attn_mask=attn_mask)
        return SlotEnvelope(x, envelope.state)


class EncoderLayer(nn.Module):
    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: int,
        dropout: float = 0.1,
        activation: str = "gelu",
    ) -> None:
        super().__init__()
        self.self_attn = nn.MultiheadAttention(
            d_model,
            n_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

        if activation not in {"gelu", "relu"}:
            raise ValueError("activation must be 'gelu' or 'relu'")
        activation_layer = nn.GELU() if activation == "gelu" else nn.ReLU()
        self.ff = nn.Sequential(
            nn.Linear(d_model, d_ff),
            activation_layer,
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        x: torch.Tensor,
        attn_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        attended, _ = self.self_attn(
            x,
            x,
            x,
            attn_mask=attn_mask,
        )
        x = self.norm1(x + self.dropout(attended))
        x = self.norm2(x + self.ff(x))
        return x


class DecoderSlot(nn.Module):
    """Parameter-free identity slot.

    PatchTST has no decoder, autoregressive loop, or decoding state. Returning the
    exact input envelope preserves both the tensor and the RevIN state without
    introducing synthetic network parameters.
    """

    def forward(self, envelope: SlotEnvelope) -> SlotEnvelope:
        return envelope


class PostprocessingSlot(nn.Module):
    """Direct multi-step prediction, output reordering, and inverse RevIN."""

    def __init__(
        self,
        d_model: int,
        patch_len: int,
        stride: int,
        pred_len: int,
        n_vars: int,
        dropout: float = 0.0,
        individual: bool = False,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.patch_len = patch_len
        self.stride = stride
        self.pred_len = pred_len
        self.n_vars = n_vars
        self.dropout_rate = dropout
        self.individual = individual
        self.head: Optional[nn.Module] = None
        self._head_patch_num: Optional[int] = None

    def _build_head(self, patch_num: int, device: torch.device) -> None:
        self.head = FlattenHead(
            d_model=self.d_model,
            patch_num=patch_num,
            pred_len=self.pred_len,
            n_vars=self.n_vars,
            head_dropout=self.dropout_rate,
            individual=self.individual,
        ).to(device)
        self._head_patch_num = patch_num

    def forward(self, envelope: SlotEnvelope) -> torch.Tensor:
        x = envelope.value
        if x.ndim != 3:
            raise ValueError(f"Expected encoded tokens (N, P, D), got {tuple(x.shape)}")

        batch_size_times_vars, patch_num, d_model = x.shape
        if d_model != self.d_model:
            raise ValueError(
                f"Expected token dimension {self.d_model}, got {d_model}"
            )
        if batch_size_times_vars % self.n_vars != 0:
            raise ValueError(
                f"Leading dimension {batch_size_times_vars} is not divisible by "
                f"n_vars={self.n_vars}"
            )
        batch_size = batch_size_times_vars // self.n_vars

        if self.head is None or self._head_patch_num != patch_num:
            self._build_head(patch_num=patch_num, device=x.device)

        # (B*enc_in, P, D) -> (B, enc_in, P, D)
        x = x.reshape(batch_size, self.n_vars, patch_num, self.d_model)
        x = self.head(x)

        # (B, enc_in, pred_len) -> (B, pred_len, enc_in)
        x = x.permute(0, 2, 1)

        state = envelope.state
        if state.std is not None:
            if state.affine_weight is not None and state.affine_bias is not None:
                x = (x - state.affine_bias) / state.affine_weight
            x = x * state.std
            if state.subtract_last is True:
                x = x + state.last
            else:
                x = x + state.mean

        return x


class FlattenHead(nn.Module):
    def __init__(
        self,
        d_model: int,
        patch_num: int,
        pred_len: int,
        n_vars: int,
        head_dropout: float = 0.0,
        individual: bool = False,
    ) -> None:
        super().__init__()
        self.individual = individual
        self.n_vars = n_vars

        if individual:
            self.linears = nn.ModuleList(
                [
                    nn.Linear(d_model * patch_num, pred_len)
                    for _ in range(n_vars)
                ]
            )
            self.dropouts = nn.ModuleList(
                [nn.Dropout(head_dropout) for _ in range(n_vars)]
            )
        else:
            self.linear = nn.Linear(d_model * patch_num, pred_len)
            self.dropout = nn.Dropout(head_dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size = x.shape[0]
        if self.individual:
            outputs = []
            for variable_index in range(self.n_vars):
                flattened = x[:, variable_index, :, :].reshape(batch_size, -1)
                output = self.linears[variable_index](flattened)
                output = self.dropouts[variable_index](output)
                outputs.append(output)
            return torch.stack(outputs, dim=1)

        flattened = x.reshape(batch_size, self.n_vars, -1)
        output = self.linear(flattened)
        return self.dropout(output)


class PatchTSTSlotAssembly(nn.Module):
    """Complete fixed-slot PatchTST assembly."""

    def __init__(
        self,
        seq_len: int,
        pred_len: int,
        d_model: int = 256,
        enc_in: int = 1,
        n_heads: int = 1,
        d_ff: int = 1024,
        e_layers: int = 1,
        patch_len: int = 16,
        stride: int = 8,
        revin: bool = True,
        subtract_last: bool = False,
        individual: bool = False,
        dropout: float = 0.1,
        activation: str = "gelu",
    ) -> None:
        super().__init__()
        self.preprocessing = PreprocessingSlot(
            d_model=d_model,
            enc_in=enc_in,
            revin=revin,
            subtract_last=subtract_last,
        )
        self.embedding_tokenization = EmbeddingTokenizationSlot(
            patch_len=patch_len,
            stride=stride,
            d_model=d_model,
            seq_len=seq_len,
            padding=True,
        )
        self.encoder = EncoderSlot(
            d_model=d_model,
            n_heads=n_heads,
            d_ff=d_ff,
            e_layers=e_layers,
            dropout=dropout,
            activation=activation,
        )
        self.decoder = DecoderSlot()
        self.postprocessing = PostprocessingSlot(
            d_model=d_model,
            patch_len=patch_len,
            stride=stride,
            pred_len=pred_len,
            n_vars=enc_in,
            dropout=dropout,
            individual=individual,
        )

    def forward(
        self,
        x: torch.Tensor,
        attn_mask: Optional[torch.Tensor] = None,
        tau: Optional[torch.Tensor] = None,
        delta: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, None]:
        # tau and delta are intentionally ignored, matching the source backbone.
        preprocessed = self.preprocessing(x)
        tokenized = self.embedding_tokenization(preprocessed)
        encoded = self.encoder(tokenized, attn_mask=attn_mask)
        decoded = self.decoder(encoded)
        prediction = self.postprocessing(decoded)
        return prediction, None


__all__ = [
    "DecoderSlot",
    "EmbeddingTokenizationSlot",
    "EncoderSlot",
    "FlattenHead",
    "PatchTSTSlotAssembly",
    "PostprocessingSlot",
    "PreprocessingSlot",
    "RevINState",
    "SlotEnvelope",
]
