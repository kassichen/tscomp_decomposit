import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class ProbAttention(nn.Module):
    def __init__(
        self,
        mask_flag=True,
        factor=5,
        scale=None,
        attention_dropout=0.1,
        output_attention=False,
    ):
        super().__init__()
        self.factor = factor
        self.scale = scale
        self.mask_flag = mask_flag
        self.output_attention = output_attention
        self.dropout = nn.Dropout(attention_dropout)

    def _prob_qk(self, q, k, sample_k, n_top):
        batch, heads, key_len, head_dim = k.shape
        query_len = q.shape[2]
        k_expand = k.unsqueeze(-3).expand(batch, heads, query_len, key_len, head_dim)
        index_sample = torch.randint(
            key_len, (query_len, sample_k), device=q.device, dtype=torch.long
        )
        query_index = torch.arange(query_len, device=q.device).unsqueeze(1)
        k_sample = k_expand[:, :, query_index, index_sample, :]
        qk_sample = torch.matmul(q.unsqueeze(-2), k_sample.transpose(-2, -1)).squeeze(-2)
        sparsity = qk_sample.max(-1)[0] - torch.div(qk_sample.sum(-1), key_len)
        top_index = sparsity.topk(n_top, sorted=False)[1]
        q_reduce = q[
            torch.arange(batch, device=q.device)[:, None, None],
            torch.arange(heads, device=q.device)[None, :, None],
            top_index,
            :,
        ]
        qk = torch.matmul(q_reduce, k.transpose(-2, -1))
        return qk, top_index

    def _initial_context(self, values, query_len):
        if not self.mask_flag:
            context = values.mean(dim=-2).unsqueeze(-2).expand(
                values.shape[0], values.shape[1], query_len, values.shape[-1]
            )
            return context.clone()
        if values.shape[-2] != query_len:
            raise ValueError('Causal ProbAttention requires equal query and value lengths')
        return values.cumsum(dim=-2)

    def _update_context(self, context, values, scores, index, attn_mask=None):
        if self.mask_flag:
            query_positions = index
            key_positions = torch.arange(values.shape[-2], device=values.device)
            causal_mask = key_positions.unsqueeze(0) > query_positions.unsqueeze(-1)
            scores = scores.masked_fill(causal_mask.unsqueeze(0).unsqueeze(0), -np.inf)

        attention = self.dropout(torch.softmax(scores, dim=-1))
        context[
            torch.arange(values.shape[0], device=values.device)[:, None, None],
            torch.arange(values.shape[1], device=values.device)[None, :, None],
            index,
            :,
        ] = torch.matmul(attention, values).type_as(context)

        if self.output_attention:
            dense = torch.ones(
                values.shape[0],
                values.shape[1],
                values.shape[2],
                values.shape[2],
                device=values.device,
                dtype=attention.dtype,
            ) / values.shape[2]
            dense[
                torch.arange(values.shape[0], device=values.device)[:, None, None],
                torch.arange(values.shape[1], device=values.device)[None, :, None],
                index,
                :,
            ] = attention
            return context, dense
        return context, None

    def forward(
        self,
        queries,
        keys,
        values,
        attn_mask=None,
        tau=None,
        delta=None,
    ):
        batch, query_len, heads, head_dim = queries.shape
        key_len = keys.shape[1]
        q = queries.transpose(2, 1)
        k = keys.transpose(2, 1)
        v = values.transpose(2, 1)

        u_part = self.factor * int(np.ceil(np.log(max(key_len, 2))).item())
        u = self.factor * int(np.ceil(np.log(max(query_len, 2))).item())
        u_part = min(u_part, key_len)
        u = min(u, query_len)

        top_scores, top_index = self._prob_qk(q, k, u_part, u)
        scale = self.scale if self.scale is not None else 1.0 / math.sqrt(head_dim)
        top_scores = top_scores * scale
        context = self._initial_context(v, query_len)
        context, attention = self._update_context(
            context, v, top_scores, top_index, attn_mask
        )
        return context.contiguous(), attention


class AttentionLayer(nn.Module):
    def __init__(self, attention, d_model, n_heads, d_keys=None, d_values=None):
        super().__init__()
        d_keys = d_keys or d_model // n_heads
        d_values = d_values or d_model // n_heads
        self.inner_attention = attention
        self.query_projection = nn.Linear(d_model, d_keys * n_heads)
        self.key_projection = nn.Linear(d_model, d_keys * n_heads)
        self.value_projection = nn.Linear(d_model, d_values * n_heads)
        self.out_projection = nn.Linear(d_values * n_heads, d_model)
        self.n_heads = n_heads

    def forward(
        self,
        queries,
        keys,
        values,
        attn_mask=None,
        tau=None,
        delta=None,
    ):
        batch, query_len, _ = queries.shape
        key_len = keys.shape[1]
        heads = self.n_heads
        q = self.query_projection(queries).view(batch, query_len, heads, -1)
        k = self.key_projection(keys).view(batch, key_len, heads, -1)
        v = self.value_projection(values).view(batch, key_len, heads, -1)
        out, attention = self.inner_attention(
            q, k, v, attn_mask, tau=tau, delta=delta
        )
        out = out.reshape(batch, query_len, -1)
        return self.out_projection(out), attention


class EncoderLayer(nn.Module):
    def __init__(self, attention, d_model, d_ff=None, dropout=0.1, activation='relu'):
        super().__init__()
        d_ff = d_ff or 4 * d_model
        self.attention = attention
        self.conv1 = nn.Conv1d(d_model, d_ff, kernel_size=1)
        self.conv2 = nn.Conv1d(d_ff, d_model, kernel_size=1)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        self.activation = F.relu if activation == 'relu' else F.gelu

    def forward(self, x, attn_mask=None, tau=None, delta=None):
        new_x, attention = self.attention(
            x, x, x, attn_mask=attn_mask, tau=tau, delta=delta
        )
        x = x + self.dropout(new_x)
        x = self.norm1(x)
        y = self.dropout(self.activation(self.conv1(x.transpose(-1, 1))))
        y = self.dropout(self.conv2(y).transpose(-1, 1))
        return self.norm2(x + y), attention


class ConvLayer(nn.Module):
    def __init__(self, c_in):
        super().__init__()
        self.downConv = nn.Conv1d(
            c_in, c_in, kernel_size=3, padding=2, padding_mode='circular'
        )
        self.norm = nn.BatchNorm1d(c_in)
        self.activation = nn.ELU()
        self.maxPool = nn.MaxPool1d(kernel_size=3, stride=2, padding=1)

    def forward(self, x):
        x = self.downConv(x.permute(0, 2, 1))
        x = self.norm(x)
        x = self.activation(x)
        x = self.maxPool(x)
        return x.transpose(1, 2)


class EncoderComponent(nn.Module):
    """Informer encoder slot. Attributes preserve the original state_dict prefix."""

    def __init__(self, configs):
        super().__init__()
        self.attn_layers = nn.ModuleList(
            [
                EncoderLayer(
                    AttentionLayer(
                        ProbAttention(
                            False,
                            configs.factor,
                            attention_dropout=configs.dropout,
                            output_attention=False,
                        ),
                        configs.d_model,
                        configs.n_heads,
                    ),
                    configs.d_model,
                    configs.d_ff,
                    dropout=configs.dropout,
                    activation=configs.activation,
                )
                for _ in range(configs.e_layers)
            ]
        )
        use_distil = configs.distil and 'forecast' in configs.task_name
        self.conv_layers = (
            nn.ModuleList(
                [ConvLayer(configs.d_model) for _ in range(configs.e_layers - 1)]
            )
            if use_distil
            else None
        )
        self.norm = nn.LayerNorm(configs.d_model)

    def forward(self, x, attn_mask=None, tau=None, delta=None):
        attentions = []
        if self.conv_layers is not None:
            for index, (attention_layer, conv_layer) in enumerate(
                zip(self.attn_layers, self.conv_layers)
            ):
                layer_delta = delta if index == 0 else None
                x, attention = attention_layer(
                    x, attn_mask=attn_mask, tau=tau, delta=layer_delta
                )
                x = conv_layer(x)
                attentions.append(attention)
            x, attention = self.attn_layers[-1](x, tau=tau, delta=None)
            attentions.append(attention)
        else:
            for attention_layer in self.attn_layers:
                x, attention = attention_layer(
                    x, attn_mask=attn_mask, tau=tau, delta=delta
                )
                attentions.append(attention)
        return self.norm(x), attentions
