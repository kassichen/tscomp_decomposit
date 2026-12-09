"""端到端装配 f_c（论文 Eq. 7 配置 c 的确定性实现）与权重映射。

Global Consolidation 的 ExecCheck 用它把各槽位组件按顺序装配成完整模型，
再把原模型 state_dict 经权重映射表加载，比较 f_c(x) vs M(x)。

权重映射（原模型前缀 -> 装配模型前缀）：
    patch_embedding. -> tokenization.
    encoder.         -> backbone.encoder.
    head.            -> output_head.
"""

import torch
import torch.nn as nn

from components import Normalization, Tokenization, Backbone, OutputHead

# 原模型 state_dict 前缀 -> 装配模型前缀
WEIGHT_MAP: list[tuple[str, str]] = [
    ("patch_embedding.", "tokenization."),
    ("encoder.", "backbone.encoder."),
    ("head.", "output_head."),
]


def remap_name(key: str):
    """单个 key 的前缀重映射；未命中返回 None。"""
    for src, dst in WEIGHT_MAP:
        if key.startswith(src):
            return dst + key[len(src):]
    return None


def remap_state_dict(original_sd: dict) -> dict:
    """把原模型 state_dict 重映射到装配模型的 key 空间。"""
    out = {}
    unmapped = []
    for k, v in original_sd.items():
        mapped = remap_name(k)
        if mapped is None:
            unmapped.append(k)
        else:
            out[mapped] = v
    if unmapped:
        raise KeyError(f"存在未映射的权重 key: {unmapped}")
    return out


class ReassembledPatchTST(nn.Module):
    """按功能槽位顺序装配的 PatchTST（long_term_forecast 分支）。

    forward 段与 models/PatchTST.py:Model.forecast 逐段对应；
    glue（permute / reshape / channel-independent 重排）不算组件，直接内联。
    """

    def __init__(self, configs, patch_len=16, stride=8):
        super().__init__()
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        padding = stride
        head_nf = configs.d_model * int((configs.seq_len - patch_len) / stride + 2)

        # 槽位装配
        self.normalization = Normalization()                                       # normalization / reverse_norm
        self.tokenization = Tokenization(configs.d_model, patch_len, stride,
                                         padding, configs.dropout)                 # embedding
        self.backbone = Backbone(configs.d_model, configs.n_heads, configs.d_ff,
                                 configs.dropout, configs.activation,
                                 configs.e_layers, configs.factor)                 # backbone
        self.output_head = OutputHead(configs.enc_in, head_nf, configs.pred_len,
                                      head_dropout=configs.dropout)                # output_head

    def forecast(self, x_enc):
        # 1) Normalization
        x = self.normalization(x_enc, mode="norm")
        # glue: (B,L,C) -> (B,C,L)
        x = x.permute(0, 2, 1)
        # 2) Tokenization (patching + input encoding), channel-independent flatten
        enc_out, n_vars = self.tokenization(x)
        # 3) Backbone
        enc_out, _ = self.backbone(enc_out)
        # glue: (B*C, Np, d) -> (B, C, Np, d) -> (B, C, d, Np)
        enc_out = torch.reshape(enc_out, (-1, n_vars, enc_out.shape[-2], enc_out.shape[-1]))
        enc_out = enc_out.permute(0, 1, 3, 2)
        # 4) Output Head
        dec_out = self.output_head(enc_out)
        # glue: (B, C, H) -> (B, H, C)
        dec_out = dec_out.permute(0, 2, 1)
        # 5) De-Normalization
        dec_out = self.normalization(dec_out, mode="denorm", horizon=self.pred_len)
        return dec_out

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None):
        dec_out = self.forecast(x_enc)
        return dec_out[:, -self.pred_len:, :]
