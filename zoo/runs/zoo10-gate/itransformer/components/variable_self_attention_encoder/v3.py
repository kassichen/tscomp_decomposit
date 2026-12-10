import torch
import torch.nn as nn


class variable_self_attention_encoder(nn.Module):
    def __init__(self, configs):
        super().__init__()

        # ---- d_model: 必须显式存在，且与输入最后一维一致 ----
        d_model = getattr(configs, 'd_model', None)
        if d_model is None:
            raise ValueError(
                'variable_self_attention_encoder requires configs.d_model to be set')
        d_model = int(d_model)

        # ---- n_heads: 显式解析并校验可整除 ----
        n_heads = getattr(configs, 'n_heads', None)
        if n_heads is None:
            n_heads = getattr(configs, 'nhead', None)
        if n_heads is None:
            raise ValueError(
                'variable_self_attention_encoder requires configs.n_heads (or nhead)')
        n_heads = int(n_heads)
        if n_heads <= 0 or d_model % n_heads != 0:
            raise ValueError(
                'd_model (%d) must be divisible by n_heads (%d)' % (d_model, n_heads))

        # ---- d_ff: 独立解析，不与 d_model 耦合 ----
        d_ff = getattr(configs, 'd_ff', None)
        if d_ff is None:
            d_ff = 4 * d_model
        d_ff = int(d_ff)

        # ---- dropout ----
        dropout = getattr(configs, 'dropout', 0.0)
        if dropout is None:
            dropout = 0.0
        dropout = float(dropout)

        # ---- activation: 保留字符串或可调用对象，不强制改写 ----
        activation = getattr(configs, 'activation', 'relu')
        if activation is None:
            activation = 'relu'

        # ---- e_layers: 显式解析并校验为正整数 ----
        e_layers = getattr(configs, 'e_layers', None)
        if e_layers is None:
            e_layers = getattr(configs, 'num_layers', None)
        if e_layers is None:
            e_layers = 1
        e_layers = int(e_layers)
        if e_layers < 1:
            raise ValueError(
                'variable_self_attention_encoder requires e_layers >= 1, got %d' % e_layers)

        self.d_model = d_model
        self.n_heads = n_heads
        self.d_ff = d_ff
        self.e_layers = e_layers

        # post-LN 结构（norm_first=False），与权重 key 中 norm1/norm2 语义一致
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_ff,
            dropout=dropout,
            activation=activation,
            batch_first=True,
            norm_first=False,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=e_layers)

    def forward(self, x):
        if x.dim() != 3:
            raise ValueError(
                'variable_self_attention_encoder expects input of shape (B, C, d), got %r'
                % (tuple(x.shape),))
        if x.size(-1) != self.d_model:
            raise ValueError(
                'variable_self_attention_encoder expects last dim == d_model (%d), got %d'
                % (self.d_model, x.size(-1)))

        # 保证连续，避免非连续输入在注意力内部产生问题
        if not x.is_contiguous():
            x = x.contiguous()

        out = self.encoder(x)

        # 显式保证输出形状为 (B, C, d_model)
        if out.size(-1) != self.d_model:
            raise RuntimeError(
                'variable_self_attention_encoder produced unexpected last dim %d'
                % out.size(-1))
        return out
