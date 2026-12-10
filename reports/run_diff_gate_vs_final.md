# 两次拆解的对比：zoo10-gate-v2 vs zoo10-final

## 过程指标

| 模型 | 阶段 A/B | 通过 A/B | max\|Δ\| A/B | 组件数 A/B | 代码版本数 A/B | 形状门 A(过/败/跳) | 形状门 B(过/败/跳) | 耗时 A/B (s) |
|---|---|---|---|---|---|---|---|---|---|
| dlinear | forward_mappings/forward_mappings | FAIL/FAIL | —/— | 4/4 | 9/8 | 3/0/1 | 3/0/1 | 2.460e+01/2.250e+01 |
| gru | done/verify | PASS/FAIL | 0.000e+00/— | 4/4 | 5/8 | 4/0/0 | 4/0/0 | 1.020e+01/1.630e+01 |
| itransformer | done/done | PASS/PASS | 0.000e+00/0.000e+00 | 4/4 | 4/5 | 4/0/0 | 4/0/0 | 9.800e+00/1.300e+01 |
| linear | done/done | PASS/PASS | 0.000e+00/0.000e+00 | 1/1 | 1/1 | 1/0/0 | 1/0/0 | 6.000e+00/3.900e+00 |
| mlp | done/done | PASS/PASS | 0.000e+00/0.000e+00 | 2/3 | 2/4 | 2/0/0 | 3/0/0 | 5.600e+00/8.000e+00 |
| nlinear | done/done | PASS/PASS | 0.000e+00/0.000e+00 | 3/3 | 6/6 | 2/0/1 | 2/0/1 | 2.160e+01/1.960e+01 |
| patchtst | verify/done | FAIL/FAIL | —/2.468e+00 | 7/7 | 15/15 | 6/0/1 | 6/0/1 | 3.530e+01/4.940e+01 |
| tcn | done/done | PASS/PASS | 0.000e+00/0.000e+00 | 2/3 | 3/5 | 2/0/0 | 3/0/0 | 9.100e+00/3.200e+01 |
| transformer | forward_mappings/verify | FAIL/FAIL | —/— | 4/4 | 4/5 | 4/0/0 | 4/0/0 | 1.210e+01/2.150e+01 |
| tsmixer | done/done | PASS/PASS | 0.000e+00/0.000e+00 | 3/3 | 4/5 | 3/0/0 | 3/0/0 | 8.000e+00/3.700e+01 |

## 代码差异

### dlinear

**dual_branch_sum**（v4 vs v4）

```diff
--- zoo10-gate-v2/dual_branch_sum/v4
+++ zoo10-final/dual_branch_sum/v4
@@ -7,18 +7,12 @@
 
     输入形状 (B*C, H) -> 输出形状 (B*C, H)。
-
-    本组件无内部参数（state_dict 为空）。两路预测由装配器通过同名属性注入：
-    self.trend_pred / self.seasonal_pred，均为形状 (B*C, H) 的张量。
-
-    契约：
-      - 装配器必须在调用 forward 之前，将形状为 (B*C, H) 的张量分别赋给
-        self.trend_pred 与 self.seasonal_pred。
-      - forward 的输入 x 仅用于形状校验（必须与两路预测形状一致），
-        不参与数值计算。
-      - 输出形状严格等于输入形状 (B*C, H)。
+    两路预测由装配器通过同名属性注入：self.trend_pred / self.seasonal_pred，
+    注入时机为 forward 调用之前（装配器在构造后、前向传播前赋值）。
+    本组件无自身参数，state_dict 为空。
     """
 
     def __init__(self, configs):
         super().__init__()
+        # 由装配器注入的两路预测张量（非参数，不进入 state_dict）
         self.trend_pred = None
         self.seasonal_pred = None
@@ -29,6 +23,6 @@
         if trend is None or seasonal is None:
             raise RuntimeError(
-                "dual_branch_sum: trend_pred / seasonal_pred 未注入，"
-                "装配器需在 forward 前设置这两个属性。"
+                "dual_branch_sum: trend_pred/seasonal_pred 未注入，"
+                "装配器必须在 forward 前设置 self.trend_pred 与 self.seasonal_pred"
             )
         if trend.shape != seasonal.shape:
@@ -37,14 +31,8 @@
                 f"{tuple(trend.shape)} vs {tuple(seasonal.shape)}"
             )
-        if x.shape != trend.shape:
+        if trend.shape != x.shape:
             raise ValueError(
-                "dual_branch_sum: 输入 x 形状与两路预测不一致: "
-                f"{tuple(x.shape)} vs {tuple(trend.shape)}"
+                "dual_branch_sum: 注入预测形状与输入 x 形状不一致: "
+                f"{tuple(trend.shape)} vs {tuple(x.shape)}"
             )
-        out = trend + seasonal
-        if out.shape != x.shape:
-            raise ValueError(
-                "dual_branch_sum: 输出形状偏离声明约束 (B*C,H): "
-                f"{tuple(out.shape)} vs {tuple(x.shape)}"
-            )
-        return out
+        return trend + seasonal
```

**seasonal_linear_head**（v1 vs v1）

```diff
--- zoo10-gate-v2/seasonal_linear_head/v1
+++ zoo10-final/seasonal_linear_head/v1
@@ -4,5 +4,5 @@
 
 class seasonal_linear_head(nn.Module):
-    """(B*C, L) -> (B*C, H)：季节分量按通道独立线性映射。"""
+    """(B*C, L) -> (B*C, H)：季节分量按通道共享权重的线性预测头。"""
 
     def __init__(self, configs):
```

**series_decomposition**（v3 vs v2）

```diff
--- zoo10-gate-v2/series_decomposition/v3
+++ zoo10-final/series_decomposition/v2
@@ -1,12 +1,9 @@
 import torch
 import torch.nn as nn
+import torch.nn.functional as F
 
 
 class MovingAvg(nn.Module):
-    """沿时间维做移动平均，两端用边缘值复制补齐（与 official series_decomp 一致）。
-
-    补齐方式与 official 一致：front 补 (k-1)//2 个首值，end 补 k//2 个末值，
-    这样对任意 kernel_size（奇/偶）AvgPool1d 输出长度都恰好等于输入长度 L。
-    """
+    """沿时间维做移动平均，两端用边缘值复制补齐（与 official series_decomp 一致）。"""
 
     def __init__(self, kernel_size):
@@ -20,26 +17,31 @@
     def forward(self, x):
         # x: (B, L, C)
+        if x.dim() != 3:
+            raise ValueError("MovingAvg expects a 3D tensor (B, L, C), got %dD" % x.dim())
         k = self.kernel_size
-        front_pad = (k - 1) // 2
-        end_pad = k // 2
-        front = x[:, 0:1, :].repeat(1, front_pad, 1)
-        end = x[:, -1:, :].repeat(1, end_pad, 1)
-        x = torch.cat([front, x, end], dim=1)     # (B, L + k - 1, C)
-        x = self.avg(x.permute(0, 2, 1))          # (B, C, L)
-        return x.permute(0, 2, 1)                 # (B, L, C)
+        if k == 1:
+            return x
+        # 与官方一致：两侧各补 (k-1)//2，偶数 kernel 时右侧多补 1，保证输出长度 == L
+        pad_left = (k - 1) // 2
+        pad_right = k - 1 - pad_left
+        # F.pad 的 replicate 模式在时间维两端复制边缘值
+        x = F.pad(x, (0, 0, pad_left, pad_right), mode="replicate")  # (B, L+k-1, C)
+        x = self.avg(x.permute(0, 2, 1))                              # (B, C, L)
+        return x.permute(0, 2, 1)
 
 
 class series_decomposition(nn.Module):
-    """趋势 = 移动平均；季节 = 原序列 - 趋势。返回 (seasonal, trend)。"""
+    """趋势 = 移动平均；季节 = 原序列 - 趋势。输出趋势，季节走状态交接。"""
 
     def __init__(self, configs):
         super().__init__()
-        kernel_size = getattr(configs, "kernel_size", None)
-        if kernel_size is None:
-            raise ValueError("configs.kernel_size is required for series_decomposition")
+        kernel_size = configs["kernel_size"] if isinstance(configs, dict) else configs.kernel_size
         self.moving_avg = MovingAvg(kernel_size)
+        self.seasonal = None
 
     def forward(self, x):
+        if x.dim() != 3:
+            raise ValueError("series_decomposition expects a 3D tensor (B, L, C), got %dD" % x.dim())
         trend = self.moving_avg(x)
-        seasonal = x - trend
-        return seasonal, trend
+        self.seasonal = x - trend
+        return trend
```

**trend_linear_head**（v1 vs v1）

```diff
--- zoo10-gate-v2/trend_linear_head/v1
+++ zoo10-final/trend_linear_head/v1
@@ -4,9 +4,5 @@
 
 class trend_linear_head(nn.Module):
-    """趋势分量线性预测头：(B*C, L) -> (B*C, H)。
-
-    对趋势分量按通道独立做线性映射，输出 H 步趋势预测。
-    内部参数命名与形状对齐原模型 linear_trend.weight / linear_trend.bias。
-    """
+    """对趋势分量按通道共享权重做线性映射：(B*C, L) -> (B*C, H)。"""
 
     def __init__(self, configs):
```

### gru
- 组件集合不同：仅 A ['channel_independent_reshape', 'channel_restore_reshape', 'linear_prediction_head']，仅 B ['channel_independence', 'channel_restore', 'linear_head']

**gru_encoder**（v1 vs v4）

```diff
--- zoo10-gate-v2/gru_encoder/v1
+++ zoo10-final/gru_encoder/v4
@@ -6,10 +6,10 @@
     def __init__(self, configs):
         super().__init__()
+        self.hidden = configs.hidden
         self.gru = nn.GRU(input_size=1, hidden_size=configs.hidden,
                           num_layers=1, batch_first=True)
 
     def forward(self, x):
-        # x: (B*C, L, 1)
-        out, _ = self.gru(x)                    # (B*C, L, hidden)
-        last = out[:, -1, :]                    # (B*C, hidden)
-        return last.unsqueeze(1)                # (B*C, 1, hidden)
+        # x: (B*C, L, 1) -> 完整逐时间步隐状态序列 (B*C, L, hidden)
+        out, _ = self.gru(x)
+        return out  # (B*C, L, hidden)
```

### itransformer
- 组件集合不同：仅 A ['variable_self_attention_encoder', 'variable_token_embedding']，仅 B ['inverted_transformer_encoder', 'variable_embedding']

**per_variable_prediction_head**（v1 vs v1）

```diff
--- zoo10-gate-v2/per_variable_prediction_head/v1
+++ zoo10-final/per_variable_prediction_head/v1
@@ -4,8 +4,8 @@
 
 class per_variable_prediction_head(nn.Module):
-    """逐变量预测头：Linear(d_model -> pred_len)，对每个变量 token 独立映射为 H 步预测。
+    """Per-variable prediction head: maps d-dim variate representation to H-step forecast.
 
-    输入: (B, C, d_model)
-    输出: (B, C, pred_len)
+    Input:  (B, C, d)
+    Output: (B, H, C)
     """
 
@@ -15,4 +15,5 @@
 
     def forward(self, x):
-        # x: (B, C, d_model)
-        return self.head(x)  # (B, C, pred_len)
+        # x: (B, C, d)
+        y = self.head(x)                 # (B, C, H)
+        return y.permute(0, 2, 1)        # (B, H, C)
```

**variable_position_encoding**（v1 vs v1）

```diff
--- zoo10-gate-v2/variable_position_encoding/v1
+++ zoo10-final/variable_position_encoding/v1
@@ -4,7 +4,7 @@
 
 class variable_position_encoding(nn.Module):
-    """可学习位置编码：加到变量 token 上，编码变量身份/顺序。
+    """可学习变量位置编码：按变量位置把 pos 加到嵌入上。
 
-    输入: (B, C, d)  ->  输出: (B, C, d)
+    输入: (B, C, d) -> 输出: (B, C, d)
     """
 
```

### linear
- 组件集合不同：仅 A ['linear_forecast_head']，仅 B ['linear_forecast']

### mlp
- 组件集合不同：仅 A []，仅 B ['gelu_activation']

**input_projection**（v1 vs v2）

```diff
--- zoo10-gate-v2/input_projection/v1
+++ zoo10-final/input_projection/v2
@@ -1,13 +1,15 @@
 import torch
 import torch.nn as nn
-import torch.nn.functional as F
 
 
 class input_projection(nn.Module):
+    """对每个通道独立地将长度 L 的输入窗口线性投影到隐层维度 32。"""
+
     def __init__(self, configs):
         super().__init__()
-        self.fc1 = nn.Linear(configs.seq_len, configs.hidden)
+        self.fc1 = nn.Linear(configs.seq_len, 32)
 
     def forward(self, x):
-        # x: (B*C, L) -> (B*C, d)
-        return F.gelu(self.fc1(x))
+        # x: (B*C, L) -> (B*C, 1, 32)
+        h = self.fc1(x)
+        return h.unsqueeze(1)
```

**output_projection**（v1 vs v1）

```diff
--- zoo10-gate-v2/output_projection/v1
+++ zoo10-final/output_projection/v1
@@ -4,6 +4,4 @@
 
 class output_projection(nn.Module):
-    """共享全连接层：把隐层 (B*C, d) 映射为 H 步预测 (B*C, H)。"""
-
     def __init__(self, configs):
         super().__init__()
@@ -11,4 +9,4 @@
 
     def forward(self, x):
-        # x: (B*C, d) -> (B*C, H)
+        # x: (B*C, 1, hidden) -> (B*C, 1, pred_len)
         return self.fc2(x)
```

### nlinear
- 组件集合不同：仅 A ['channel_linear_head', 'last_value_addback', 'last_value_shift']，仅 B ['channel_independent_linear', 'instance_last_shift', 'output_unshift']

### patchtst
- 组件集合不同：仅 A ['reverse_norm']，仅 B ['denorm']

**channel_independence**（v1 vs v1）

```diff
--- zoo10-gate-v2/channel_independence/v1
+++ zoo10-final/channel_independence/v1
@@ -4,10 +4,9 @@
 
 class channel_independence(nn.Module):
-    """Channel independence: fold the channel dimension into the batch dimension.
+    """Channel independence: fold the variate dimension into the batch dimension
+    so that each variate is processed independently by a shared encoder.
 
-    Input:  (B, L, C)
-    Output: (B*C, L)
-
-    Each variable is processed independently with shared weights downstream.
+    Input:  x: [B, L, C]
+    Output: [B*C, L]
     """
 
@@ -17,7 +16,6 @@
 
     def forward(self, x):
-        # x: (B, L, C) -> (B, C, L) -> (B*C, L)
-        B, L, C = x.shape
+        # x: [B, L, C] -> [B, C, L] -> [B*C, L]
         x = x.permute(0, 2, 1)
-        x = x.reshape(B * C, L)
+        x = x.reshape(-1, x.shape[-1])
         return x
```

**flatten_head**（v2 vs v1）

```diff
--- zoo10-gate-v2/flatten_head/v2
+++ zoo10-final/flatten_head/v1
@@ -4,36 +4,30 @@
 
 class flatten_head(nn.Module):
-    """PatchTST FlattenHead: (B*C, d_model, patch_num) -> (B*C, H).
+    """FlattenHead: (B*C, d_model, patch_num) -> (B*C, pred_len).
 
-    Flattens the last two dims (d_model, patch_num) in row-major order
-    (matching nn.Flatten(start_dim=-2)), applies a Linear projection to the
-    target window length, then dropout.
+    Flattens the last two dims (d_model, patch_num) in the same order as the
+    official ``nn.Flatten(start_dim=-2)``, then applies Linear + Dropout.
     """
 
     def __init__(self, configs):
         super().__init__()
-        self.patch_len = getattr(configs, 'patch_len', 16)
-        self.stride = getattr(configs, 'stride', 8)
-        self.seq_len = configs.seq_len
-        self.d_model = configs.d_model
+        self.d_model = int(configs.d_model)
+        self.patch_len = int(getattr(configs, 'patch_len', 16))
+        self.stride = int(getattr(configs, 'stride', 8))
+        self.seq_len = int(configs.seq_len)
+        self.pred_len = int(configs.pred_len)
         self.patch_num = int((self.seq_len - self.patch_len) / self.stride + 2)
+        self.head_nf = self.d_model * self.patch_num
+        self.dropout_p = float(getattr(configs, 'dropout', 0.0))
 
-        task_name = getattr(configs, 'task_name', 'long_term_forecast')
-        if task_name in ('long_term_forecast', 'short_term_forecast'):
-            self.target_window = configs.pred_len
-        else:
-            self.target_window = configs.seq_len
-
-        self.head_nf = self.d_model * self.patch_num
-        self.head_dropout = getattr(configs, 'dropout', 0.0)
-
+        # Named to match original state_dict keys: head.linear.weight / head.linear.bias
         self.head = nn.Module()
-        self.head.linear = nn.Linear(self.head_nf, self.target_window)
-        self.head.dropout = nn.Dropout(self.head_dropout)
+        self.head.linear = nn.Linear(self.head_nf, self.pred_len)
+        self.head.dropout = nn.Dropout(self.dropout_p)
 
     def forward(self, x):
-        # x: [B*C, d_model, patch_num]
-        x = x.flatten(start_dim=-2)
-        x = self.head.linear(x)
+        # x: (B*C, d_model, patch_num)
+        x = x.flatten(start_dim=-2)          # (B*C, d_model * patch_num)
+        x = self.head.linear(x)              # (B*C, pred_len)
         x = self.head.dropout(x)
         return x
```

**instance_norm**（v1 vs v1）

```diff
--- zoo10-gate-v2/instance_norm/v1
+++ zoo10-final/instance_norm/v1
@@ -4,11 +4,11 @@
 
 class instance_norm(nn.Module):
-    """Instance normalization (RevIN-style) matching PatchTST's inline normalization.
+    """Instance normalization over the time dimension (Non-stationary Transformer style).
 
     Input:  (B, L, C)
     Output: (B, L, C)
 
-    Saves per-sample mean and stdev on the instance so a later de-normalization
-    component can reuse them (self.means, self.stdev).
+    Saves the per-sample mean and stdev on the instance so that a later
+    de-normalization component can invert the transform.
     """
 
@@ -20,5 +20,4 @@
 
     def forward(self, x):
-        # x: (B, L, C)
         self.means = x.mean(1, keepdim=True).detach()
         x = x - self.means
```

**patch_embedding**（v4 vs v4）

```diff
--- zoo10-gate-v2/patch_embedding/v4
+++ zoo10-final/patch_embedding/v4
@@ -5,4 +5,6 @@
 
 class PositionalEmbedding(nn.Module):
+    """Sinusoidal positional embedding, buffer shape (1, max_len, d_model)."""
+
     def __init__(self, d_model, max_len=5000):
         super(PositionalEmbedding, self).__init__()
@@ -14,5 +16,8 @@
 
         pe[:, 0::2] = torch.sin(position * div_term)
-        pe[:, 1::2] = torch.cos(position * div_term)
+        if d_model % 2 == 0:
+            pe[:, 1::2] = torch.cos(position * div_term)
+        else:
+            pe[:, 1::2] = torch.cos(position * div_term[:-1])
 
         pe = pe.unsqueeze(0)
@@ -20,35 +25,48 @@
 
     def forward(self, x):
-        # x: (B*C, Np, d_model); 位置编码按 patch 索引取用
-        n = x.size(1)
-        if n > self.pe.size(1):
+        # x: (N, L, d_model) or (N, L); return (1, L, d_model)
+        seq_len = x.size(1)
+        if seq_len > self.pe.size(1):
             raise ValueError(
-                f"patch number {n} exceeds positional embedding max_len {self.pe.size(1)}")
-        return self.pe[:, :n]
+                "PositionalEmbedding: sequence length {} exceeds max_len {}".format(
+                    seq_len, self.pe.size(1)))
+        return self.pe[:, :seq_len]
+
+
+class PatchEmbedding(nn.Module):
+    def __init__(self, d_model, patch_len, stride, padding, dropout):
+        super(PatchEmbedding, self).__init__()
+        self.patch_len = patch_len
+        self.stride = stride
+        self.padding_patch_layer = nn.ReplicationPad1d((0, padding))
+        self.value_embedding = nn.Linear(patch_len, d_model, bias=False)
+        self.position_embedding = PositionalEmbedding(d_model)
+        self.dropout = nn.Dropout(dropout)
+
+    def forward(self, x):
+        # x: (N, L) 2D input
+        x = self.padding_patch_layer(x)
+        x = x.unfold(dimension=-1, size=self.patch_len, step=self.stride)
+        # x: (N, Np, patch_len)
+        x = self.value_embedding(x) + self.position_embedding(x)
+        return self.dropout(x)
 
 
 class patch_embedding(nn.Module):
-    """PatchTST patching + value/position embedding + dropout.
-
-    Input:  (B*C, L)
-    Output: (B*C, Np, d_model)
-    """
+    """ReplicationPad1d + unfold patching + linear projection + sinusoidal positional embedding + dropout."""
 
     def __init__(self, configs):
         super().__init__()
-        self.patch_len = getattr(configs, 'patch_len', 16)
-        self.stride = getattr(configs, 'stride', 8)
-        # 原模型 PatchEmbedding 中 padding = stride（尾部 ReplicationPad1d）
-        padding = getattr(configs, 'padding', self.stride)
-        self.padding_patch_layer = nn.ReplicationPad1d((0, padding))
-        self.value_embedding = nn.Linear(self.patch_len, configs.d_model, bias=False)
-        self.position_embedding = PositionalEmbedding(configs.d_model)
-        self.dropout = nn.Dropout(configs.dropout)
+        patch_len = getattr(configs, 'patch_len', 16)
+        stride = getattr(configs, 'stride', 8)
+        padding = getattr(configs, 'padding', stride)
+        self.patch_embedding = PatchEmbedding(
+            configs.d_model, patch_len, stride, padding, configs.dropout)
 
     def forward(self, x):
-        # x: (B*C, L)
-        x = self.padding_patch_layer(x)
-        x = x.unfold(dimension=-1, size=self.patch_len, step=self.stride)
-        # x: (B*C, Np, patch_len)
-        x = self.value_embedding(x) + self.position_embedding(x)
-        return self.dropout(x)
+        # Accept (B*C, L) 2D input; if (B, C, L) flatten to (B*C, L)
+        if x.dim() == 3:
+            b, c, l = x.shape
+            x = x.reshape(b * c, l)
+        out = self.patch_embedding(x)
+        return out
```
- reverse_channel：最终代码逐字相同

**transformer_encoder**（v3 vs v2）

```diff
--- zoo10-gate-v2/transformer_encoder/v3
+++ zoo10-final/transformer_encoder/v2
@@ -1,6 +1,6 @@
-import math
 import torch
 import torch.nn as nn
 import torch.nn.functional as F
+from math import sqrt
 
 
@@ -13,9 +13,10 @@
         if self.contiguous:
             return x.transpose(*self.dims).contiguous()
-        return x.transpose(*self.dims)
+        else:
+            return x.transpose(*self.dims)
 
 
 class FullAttention(nn.Module):
-    def __init__(self, mask_flag=False, factor=5, scale=None, attention_dropout=0.1, output_attention=False):
+    def __init__(self, mask_flag=True, factor=5, scale=None, attention_dropout=0.1, output_attention=False):
         super().__init__()
         self.scale = scale
@@ -27,5 +28,5 @@
         B, L, H, E = queries.shape
         _, S, _, D = values.shape
-        scale = self.scale or 1.0 / math.sqrt(E)
+        scale = self.scale or 1. / sqrt(E)
 
         scores = torch.einsum("blhe,bshe->bhls", queries, keys)
@@ -33,8 +34,8 @@
         if self.mask_flag:
             if attn_mask is None:
-                attn_mask = torch.triu(
-                    torch.ones(L, S, device=queries.device, dtype=torch.bool), diagonal=1
-                )
-            scores = scores.masked_fill(attn_mask, -float("inf"))
+                attn_mask = torch.triu(torch.ones(L, S, device=queries.device, dtype=torch.bool), diagonal=1)
+                scores.masked_fill_(attn_mask[None, None, :, :], -float('inf'))
+            else:
+                scores.masked_fill_(attn_mask.mask, -float('inf'))
 
         A = self.dropout(torch.softmax(scale * scores, dim=-1))
@@ -43,5 +44,6 @@
         if self.output_attention:
             return V.contiguous(), A
-        return V.contiguous(), None
+        else:
+            return V.contiguous(), None
 
 
@@ -68,7 +70,5 @@
         values = self.value_projection(values).view(B, S, H, -1)
 
-        out, attn = self.inner_attention(
-            queries, keys, values, attn_mask, tau=tau, delta=delta
-        )
+        out, attn = self.inner_attention(queries, keys, values, attn_mask, tau=tau, delta=delta)
         out = out.view(B, L, -1)
 
@@ -89,7 +89,5 @@
 
     def forward(self, x, attn_mask=None, tau=None, delta=None):
-        new_x, attn = self.attention(
-            x, x, x, attn_mask=attn_mask, tau=tau, delta=delta
-        )
+        new_x, attn = self.attention(x, x, x, attn_mask=attn_mask, tau=tau, delta=delta)
         x = x + self.dropout(new_x)
 
@@ -119,7 +117,6 @@
             attns.append(attn)
         else:
-            for i, attn_layer in enumerate(self.attn_layers):
-                d = delta if i == 0 else None
-                x, attn = attn_layer(x, attn_mask=attn_mask, tau=tau, delta=d)
+            for attn_layer in self.attn_layers:
+                x, attn = attn_layer(x, attn_mask=attn_mask, tau=tau, delta=delta)
                 attns.append(attn)
 
@@ -137,25 +134,18 @@
                 EncoderLayer(
                     AttentionLayer(
-                        FullAttention(
-                            False,
-                            configs.factor,
-                            attention_dropout=configs.dropout,
-                            output_attention=False,
-                        ),
-                        configs.d_model,
-                        configs.n_heads,
-                    ),
+                        FullAttention(False, configs.factor, attention_dropout=configs.dropout,
+                                      output_attention=False),
+                        configs.d_model, configs.n_heads),
                     configs.d_model,
                     configs.d_ff,
                     dropout=configs.dropout,
-                    activation=configs.activation,
-                )
-                for _ in range(configs.e_layers)
+                    activation=configs.activation
+                ) for _ in range(configs.e_layers)
             ],
             norm_layer=nn.Sequential(
                 Transpose(1, 2),
                 nn.BatchNorm1d(configs.d_model),
-                Transpose(1, 2),
-            ),
+                Transpose(1, 2)
+            )
         )
 
```

### tcn
- 组件集合不同：仅 A ['dilated_conv_block']，仅 B ['depthwise_conv2', 'dilated_depthwise_conv1']
- linear_output_head：最终代码逐字相同

### transformer
- 组件集合不同：仅 A ['output_head']，仅 B ['prediction_head']

**input_projection**（v1 vs v2）

```diff
--- zoo10-gate-v2/input_projection/v1
+++ zoo10-final/input_projection/v2
@@ -3,5 +3,7 @@
 
 
-class input_projection(nn.Module):
+class InputProjection(nn.Module):
+    """输入通道混合线性投影：将 (B, L, C) 映射到 (B, L, d_model)。"""
+
     def __init__(self, configs):
         super().__init__()
@@ -10,2 +12,6 @@
     def forward(self, x):
         return self.embed(x)
+
+
+# 组件名别名：确保以 input_projection 名称可被检索/注册
+input_projection = InputProjection
```
- positional_encoding：最终代码逐字相同
- transformer_encoder：最终代码逐字相同

### tsmixer
- feature_mixing：最终代码逐字相同
- output_head：最终代码逐字相同
- time_mixing：最终代码逐字相同
