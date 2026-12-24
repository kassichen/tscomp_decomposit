import math
from typing import List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class PreprocessingSlot(nn.Module):
    def __init__(self, seq_len: int, seg_len: int = 12):
        super().__init__()
        self.seq_len = seq_len
        self.seg_len = seg_len
        self.pad_in_len = math.ceil(seq_len / seg_len) * seg_len
        self.padding = nn.ReplicationPad1d((0, self.pad_in_len - seq_len))

    def forward(self, x_enc: torch.Tensor) -> torch.Tensor:
        # [B, L, D] -> [B, D, L]
        x = x_enc.permute(0, 2, 1)
        # Right-end replication padding preserves the original values and makes
        # the final segment complete without changing the leading observations.
        return self.padding(x)


class EmbeddingTokenizationSlot(nn.Module):
    def __init__(self, enc_in: int, seq_len: int, d_model: int, seg_len: int = 12):
        super().__init__()
        self.enc_in = enc_in
        self.seg_len = seg_len
        self.pad_in_len = math.ceil(seq_len / seg_len) * seg_len
        self.in_seg_num = self.pad_in_len // seg_len

        self.value_embedding = nn.Linear(seg_len, d_model, bias=False)

        pe = torch.zeros(self.in_seg_num, d_model)
        position = torch.arange(0, self.in_seg_num, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float32)
            * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("position_embedding", pe.unsqueeze(0))

        self.enc_pos_embedding = nn.Parameter(
            torch.randn(1, enc_in, self.in_seg_num, d_model)
        )
        self.pre_norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, D, L_pad]
        b, d, _ = x.shape
        patches = x.unfold(dimension=-1, size=self.seg_len, step=self.seg_len)
        # [B, D, S, R] -> [B*D, S, R]
        patches = patches.reshape(b * d, patches.shape[-2], patches.shape[-1])
        tokens = self.value_embedding(patches)
        tokens = tokens + self.position_embedding
        tokens = tokens.reshape(b, d, self.in_seg_num, -1)
        tokens = tokens + self.enc_pos_embedding
        return self.pre_norm(tokens)


class AttentionLayer(nn.Module):
    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1):
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.query_projection = nn.Linear(d_model, d_model)
        self.key_projection = nn.Linear(d_model, d_model)
        self.value_projection = nn.Linear(d_model, d_model)
        self.out_projection = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        b, lq, _ = q.shape
        lk = k.shape[1]
        q = self.query_projection(q).view(b, lq, self.n_heads, self.d_head).transpose(1, 2)
        k = self.key_projection(k).view(b, lk, self.n_heads, self.d_head).transpose(1, 2)
        v = self.value_projection(v).view(b, lk, self.n_heads, self.d_head).transpose(1, 2)
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_head)
        attn = self.dropout(torch.softmax(scores, dim=-1))
        out = torch.matmul(attn, v).transpose(1, 2).reshape(b, lq, -1)
        return self.out_projection(out)


class TwoStageAttentionLayer(nn.Module):
    def __init__(self, seg_num: int, factor: int, d_model: int, n_heads: int,
                 d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.factor = factor
        self.time_attention = AttentionLayer(d_model, n_heads, dropout)
        self.dim_sender = AttentionLayer(d_model, n_heads, dropout)
        self.dim_receiver = AttentionLayer(d_model, n_heads, dropout)
        self.router = nn.Parameter(torch.randn(seg_num, factor, d_model))
        self.dropout = nn.Dropout(dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.norm4 = nn.LayerNorm(d_model)
        self.MLP1 = nn.Sequential(
            nn.Linear(d_model, d_ff), nn.GELU(), nn.Linear(d_ff, d_model)
        )
        self.MLP2 = nn.Sequential(
            nn.Linear(d_model, d_ff), nn.GELU(), nn.Linear(d_ff, d_model)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, d, s, dm = x.shape

        # Cross-time stage: each variable attends over its own time segments.
        time_in = x.reshape(b * d, s, dm)
        time_enc = self.time_attention(time_in, time_in, time_in)
        dim_in = time_in + self.dropout(time_enc)
        dim_in = self.norm1(dim_in)
        dim_in = dim_in + self.dropout(self.MLP1(dim_in))
        dim_in = self.norm2(dim_in)

        # Cross-dimension stage: router vectors aggregate and redistribute
        # information among variables for each segment.
        dim_send = dim_in.reshape(b * d, s, dm).transpose(0, 1).reshape(b * s, d, dm)
        batch_router = self.router.unsqueeze(0).expand(b, -1, -1, -1).reshape(b * s, self.factor, dm)
        dim_buffer = self.dim_sender(batch_router, dim_send, dim_send)
        dim_receive = self.dim_receiver(dim_send, dim_buffer, dim_buffer)
        dim_enc = dim_send + self.dropout(dim_receive)
        dim_enc = self.norm3(dim_enc)
        dim_enc = dim_enc + self.dropout(self.MLP2(dim_enc))
        dim_enc = self.norm4(dim_enc)

        # [B*S, D, dm] -> [B, D, S, dm]
        return dim_enc.reshape(b, s, d, dm).transpose(1, 2).contiguous()


class SegMerging(nn.Module):
    def __init__(self, d_model: int, win_size: int):
        super().__init__()
        self.win_size = win_size
        self.linear_trans = nn.Linear(win_size * d_model, d_model)
        self.norm = nn.LayerNorm(win_size * d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, d, s, dm = x.shape
        remainder = s % self.win_size
        if remainder != 0:
            missing = self.win_size - remainder
            x = torch.cat((x, x[:, :, -missing:, :]), dim=2)
        merged = []
        for i in range(self.win_size):
            merged.append(x[:, :, i::self.win_size, :])
        x = torch.cat(merged, dim=-1)
        return self.linear_trans(self.norm(x))


class ScaleBlock(nn.Module):
    def __init__(self, seg_num: int, factor: int, d_model: int, n_heads: int,
                 d_ff: int, dropout: float, win_size: int):
        super().__init__()
        self.merge_layer = SegMerging(d_model, win_size) if win_size > 1 else None
        self.layer = TwoStageAttentionLayer(
            seg_num, factor, d_model, n_heads, d_ff, dropout
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.merge_layer is not None:
            x = self.merge_layer(x)
        return self.layer(x)


class EncoderSlot(nn.Module):
    def __init__(self, seq_len: int, enc_in: int, d_model: int, n_heads: int,
                 d_ff: int, e_layers: int, dropout: float, factor: int,
                 seg_len: int = 12, win_size: int = 2):
        super().__init__()
        self.seg_len = seg_len
        self.win_size = win_size
        self.in_seg_num = math.ceil(seq_len / seg_len)
        blocks = []
        for layer_idx in range(e_layers):
            current_seg_num = self.in_seg_num if layer_idx == 0 else math.ceil(
                self.in_seg_num / (win_size ** layer_idx)
            )
            blocks.append(
                ScaleBlock(
                    current_seg_num,
                    factor,
                    d_model,
                    n_heads,
                    d_ff,
                    dropout,
                    1 if layer_idx == 0 else win_size,
                )
            )
        self.encode_blocks = nn.ModuleList(blocks)

    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        outputs = [x]
        for block in self.encode_blocks:
            x = block(x)
            outputs.append(x)
        return outputs


class DecoderLayer(nn.Module):
    def __init__(self, seg_num: int, factor: int, d_model: int, n_heads: int,
                 d_ff: int, dropout: float, seg_len: int):
        super().__init__()
        self.self_attention = TwoStageAttentionLayer(
            seg_num, factor, d_model, n_heads, d_ff, dropout
        )
        self.cross_attention = AttentionLayer(d_model, n_heads, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        self.MLP1 = nn.Sequential(
            nn.Linear(d_model, d_model), nn.GELU(), nn.Linear(d_model, d_model)
        )
        self.linear_pred = nn.Linear(d_model, seg_len)

    def forward(self, x: torch.Tensor, cross: torch.Tensor):
        b, d, s, dm = x.shape
        x = self.self_attention(x)

        q = x.reshape(b * d, s, dm)
        kv = cross.reshape(b * d, cross.shape[2], dm)
        tmp = self.cross_attention(q, kv, kv)
        x_flat = q + self.dropout(tmp)
        x_flat = self.norm1(x_flat)
        x_flat = x_flat + self.MLP1(x_flat)
        dec_output = self.norm2(x_flat)
        dec_output = dec_output.reshape(b, d, s, dm)
        layer_predict = self.linear_pred(dec_output)
        layer_predict = layer_predict.reshape(b, d, s * self.linear_pred.out_features)
        return dec_output, layer_predict


class DecoderSlot(nn.Module):
    def __init__(self, enc_in: int, pred_len: int, d_model: int, n_heads: int,
                 d_ff: int, e_layers: int, dropout: float, factor: int,
                 seg_len: int = 12):
        super().__init__()
        self.seg_len = seg_len
        self.pad_out_len = math.ceil(pred_len / seg_len) * seg_len
        self.out_seg_num = self.pad_out_len // seg_len
        self.dec_pos_embedding = nn.Parameter(
            torch.randn(1, enc_in, self.out_seg_num, d_model)
        )
        layers = []
        for _ in range(e_layers + 1):
            layers.append(
                DecoderLayer(
                    self.out_seg_num, factor, d_model, n_heads, d_ff,
                    dropout, seg_len
                )
            )
        self.decode_layers = nn.ModuleList(layers)

    def forward(self, encoder_outputs: List[torch.Tensor]) -> torch.Tensor:
        if len(encoder_outputs) < len(self.decode_layers):
            raise ValueError("decoder requires one encoder output per decoder layer")
        b = encoder_outputs[0].shape[0]
        d = encoder_outputs[0].shape[1]
        x = self.dec_pos_embedding.expand(b, -1, -1, -1)
        final_predict = None
        for idx, layer in enumerate(self.decode_layers):
            x, layer_predict = layer(x, encoder_outputs[idx])
            final_predict = (
                layer_predict if final_predict is None
                else final_predict + layer_predict
            )
        # [B, D, S*12] -> [B, S*12, D]
        return final_predict.transpose(1, 2).contiguous()


class FlattenHead(nn.Module):
    def __init__(self, n_vars: int, nf: int, target_window: int, dropout: float):
        super().__init__()
        self.flatten = nn.Flatten(start_dim=-2)
        self.linear = nn.Linear(nf, target_window)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.flatten(x)
        return self.dropout(self.linear(x))


class PostprocessingSlot(nn.Module):
    def __init__(self, task_name: str, enc_in: int, d_model: int,
                 out_seg_num: int, seq_len: int, pred_len: int,
                 num_class: int, dropout: float):
        super().__init__()
        self.task_name = task_name
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.head_nf = d_model * out_seg_num
        if task_name in ("imputation", "anomaly_detection"):
            self.head = FlattenHead(enc_in, self.head_nf, seq_len, dropout)
        elif task_name == "classification":
            self.flatten = nn.Flatten(start_dim=-2)
            self.dropout = nn.Dropout(dropout)
            self.projection = nn.Linear(self.head_nf * enc_in, num_class)

    def forecast(self, decoder_output: torch.Tensor) -> torch.Tensor:
        return decoder_output[:, -self.pred_len:, :]

    def reconstruction(self, encoder_output: torch.Tensor) -> torch.Tensor:
        # [B,D,S,d] -> [B,D,d,S] -> [B,D,d*S] -> [B,D,L] -> [B,L,D]
        x = encoder_output.permute(0, 1, 3, 2)
        x = self.head(x)
        return x.permute(0, 2, 1)

    def classification(self, encoder_output: torch.Tensor) -> torch.Tensor:
        x = encoder_output.permute(0, 1, 3, 2)
        x = self.flatten(x)
        x = self.dropout(x)
        x = x.reshape(x.shape[0], -1)
        return self.projection(x)

    def forward(self, value: torch.Tensor, task_name: Optional[str] = None) -> torch.Tensor:
        task = task_name or self.task_name
        if task in ("long_term_forecast", "short_term_forecast"):
            return self.forecast(value)
        if task in ("imputation", "anomaly_detection"):
            return self.reconstruction(value)
        if task == "classification":
            return self.classification(value)
        raise ValueError("unsupported task: " + task)
