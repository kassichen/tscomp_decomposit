# run zoo10-final

## dlinear：forward_mappings / FAIL / max|Δ|=— / 组件 4 / 代码版本 8 / 形状门 3过 0败 1跳过 / 错误 RuntimeError: forwardMappings 生成失败: ['形状衔接断裂（上一段的输出形状必须等于下一段的输入形状；多余的 glue 要删掉，缺的 glue 要补上）: ["trend_linear_head((\'B*C\
# zoo10-final / dlinear：修复前后代码对比

## dual_branch_sum（4 版）
- v1：首次生成
- v2：修复 ← ['两路预测通过 self.trend_pred / self.seasonal_pred 属性注入，但这两个属性在 __init__ 中被初始化为 None，且未注册为 buffer/parameter；若装配器在 forward 前未正确赋值，forward 会静默退化为 x + x（即 2x），机制错误且无报错，存在隐患', 'forward 中 trend/seasonal 的 None 回退逻辑掩盖了注入失败，建议直接使用 self.trend_pred + self.seasonal_pred 或显式断言，避免静默错误', '未校验 trend_pred 与 seasonal_pred 的形状是否均为 (B*C, H)，若注入形状不一致，逐元素相加会广播或报错，缺少形状一致性保障', '规划声明本组件无自身参数，state_dict 为空，代码符合；但属性注入方式依赖装配器约定，代码中未体现与装配器接口的明确契约（如注入时机、命名），存在集成风险']
- v3：修复 ← ['forward 完全忽略输入 x，输出仅由外部注入的 self.trend_pred/self.seasonal_pred 决定，未对输入 (B*C,H) 做任何处理，机制实现与声明的输入输出约束脱节', '将两路预测作为非参数属性由装配器在 forward 前注入，属于隐式外部状态依赖，无法通过 state_dict 加载/保存，与常规模块语义不符，且装配器若未注入则运行时报错', '未校验 trend_pred/seasonal_pred 的形状是否等于输入 x 的形状 (B*C,H)，仅校验两者彼此一致，可能输出与声明约束不符的形状', 'state_dict 为空，若规划期望通过权重键加载融合参数（如可学习加权），则参数命名/形状未与 weight_keys 对齐（当前 weight_keys 为空，需确认是否应存在融合权重）']
- v4：修复 ← ['融合实现依赖装配器在 forward 前注入 self.trend_pred/self.seasonal_pred 外部张量，而非从输入 x 或模块内部计算两路预测；规划未说明该注入机制，存在 plan-code 一致性风险（若装配器不注入则 forward 直接报错）', 'forward 实际返回 trend + seasonal，完全忽略输入 x（仅用于形状校验），输入到输出的数据通路与 (B*C,H)->(B*C,H) 的声明约束在语义上不匹配，需确认装配器确实以属性注入方式提供两路预测', 'state_dict 为空且无参数，与必须对齐的 weight_keys（空列表）一致，但需确认装配器不会期望该槽位持有可学习融合权重']

```diff
--- v1
+++ v2
@@ -7,15 +7,27 @@
 
     输入形状 (B*C, H) -> 输出形状 (B*C, H)。
-    两路预测由装配器通过同名属性注入：self.trend_pred / self.seasonal_pred。
-    本组件无自身参数。
+    两路预测由装配器通过同名属性注入：self.trend_pred / self.seasonal_pred，
+    注入时机为 forward 调用之前（装配器在构造后、前向传播前赋值）。
+    本组件无自身参数，state_dict 为空。
     """
 
     def __init__(self, configs):
         super().__init__()
+        # 由装配器注入的两路预测张量（非参数，不进入 state_dict）
         self.trend_pred = None
         self.seasonal_pred = None
 
     def forward(self, x):
-        trend = self.trend_pred if self.trend_pred is not None else x
-        seasonal = self.seasonal_pred if self.seasonal_pred is not None else x
+        trend = self.trend_pred
+        seasonal = self.seasonal_pred
+        if trend is None or seasonal is None:
+            raise RuntimeError(
+                "dual_branch_sum: trend_pred/seasonal_pred 未注入，"
+                "装配器必须在 forward 前设置 self.trend_pred 与 self.seasonal_pred"
+            )
+        if trend.shape != seasonal.shape:
+            raise ValueError(
+                "dual_branch_sum: trend_pred 与 seasonal_pred 形状不一致: "
+                f"{tuple(trend.shape)} vs {tuple(seasonal.shape)}"
+            )
         return trend + seasonal
```

```diff
--- v2
+++ v3
@@ -31,3 +31,8 @@
                 f"{tuple(trend.shape)} vs {tuple(seasonal.shape)}"
             )
+        if trend.shape != x.shape:
+            raise ValueError(
+                "dual_branch_sum: 注入预测形状与输入 x 形状不一致: "
+                f"{tuple(trend.shape)} vs {tuple(x.shape)}"
+            )
         return trend + seasonal
```

_v3 与 v4 完全相同_

## seasonal_linear_head（1 版）
- v1：首次生成

## series_decomposition（2 版）
- v1：首次生成
- v2：修复 ← ['MovingAvg 的补齐逻辑在 kernel_size 为偶数时与官方实现不一致：官方 series_decomp 使用 padding=(kernel_size-1)//2 并配合 AvgPool1d 的 count_include_pad=False，或直接使用 F.pad 的 replicate 模式；此处手工 repeat 补齐在偶数 kernel 下会少补一侧，导致输出长度与输入不一致（L+2*pad-kernel_size+1 != L），违反 (B,L,C)->(B,L,C) 形状约束', '季节分量通过 self.seasonal 属性做状态交接，而非作为 forward 的返回值或显式输出；若下游组件在 forward 中读取该属性，需保证调用顺序，且该属性未在 state_dict 中注册（普通属性），存在隐式耦合风险，规划未明确此交接机制', 'MovingAvg 未对 kernel_size 做奇数校验，也未处理 kernel_size=1 的边界情况（pad=0 时 repeat(1,0,1) 行为需确认）', 'configs.kernel_size 的访问假设 configs 为对象属性；若 configs 为 dict 则失败，需与规划中的配置约定对齐', '未声明或校验输入张量维度为 3（B,L,C）；若输入为 2D 会在 permute 处报错，缺少形状断言']

```diff
--- v1
+++ v2
@@ -1,4 +1,5 @@
 import torch
 import torch.nn as nn
+import torch.nn.functional as F
 
 
@@ -8,4 +9,7 @@
     def __init__(self, kernel_size):
         super().__init__()
+        kernel_size = int(kernel_size)
+        if kernel_size < 1:
+            raise ValueError("kernel_size must be >= 1, got %r" % (kernel_size,))
         self.kernel_size = kernel_size
         self.avg = nn.AvgPool1d(kernel_size=kernel_size, stride=1, padding=0)
@@ -13,9 +17,15 @@
     def forward(self, x):
         # x: (B, L, C)
-        pad = (self.kernel_size - 1) // 2
-        front = x[:, 0:1, :].repeat(1, pad, 1)
-        end = x[:, -1:, :].repeat(1, pad, 1)
-        x = torch.cat([front, x, end], dim=1)     # (B, L+2*pad, C)
-        x = self.avg(x.permute(0, 2, 1))          # (B, C, L)
+        if x.dim() != 3:
+            raise ValueError("MovingAvg expects a 3D tensor (B, L, C), got %dD" % x.dim())
+        k = self.kernel_size
+        if k == 1:
+            return x
+        # 与官方一致：两侧各补 (k-1)//2，偶数 kernel 时右侧多补 1，保证输出长度 == L
+        pad_left = (k - 1) // 2
+        pad_right = k - 1 - pad_left
+        # F.pad 的 replicate 模式在时间维两端复制边缘值
+        x = F.pad(x, (0, 0, pad_left, pad_right), mode="replicate")  # (B, L+k-1, C)
+        x = self.avg(x.permute(0, 2, 1))                              # (B, C, L)
         return x.permute(0, 2, 1)
 
@@ -26,8 +36,11 @@
     def __init__(self, configs):
         super().__init__()
-        self.moving_avg = MovingAvg(configs.kernel_size)
+        kernel_size = configs["kernel_size"] if isinstance(configs, dict) else configs.kernel_size
+        self.moving_avg = MovingAvg(kernel_size)
         self.seasonal = None
 
     def forward(self, x):
+        if x.dim() != 3:
+            raise ValueError("series_decomposition expects a 3D tensor (B, L, C), got %dD" % x.dim())
         trend = self.moving_avg(x)
         self.seasonal = x - trend
```

## trend_linear_head（1 版）
- v1：首次生成

## gru：verify / FAIL / max|Δ|=— / 组件 4 / 代码版本 8 / 形状门 4过 0败 0跳过 / 错误 AssertionError: linear_head 输入最后一维应为 32，实际 3072
# zoo10-final / gru：修复前后代码对比

## channel_independence（1 版）
- v1：首次生成

## channel_restore（1 版）
- v1：首次生成

## gru_encoder（4 版）
- v1：首次生成
- v2：修复 ← ['确定性检查「shape_run」未通过：形状不符：按声明输入 (28, 96, 1) 前向，实际输出 (28, 32)，但声明输出是 (28, 96, 32)']
- v3：修复 ← ['规划要求取最后隐状态作为序列表示，但 forward 返回的是完整输出序列 out（形状 (B*C,L,hidden)），而非最后隐状态 h_n（形状 (B*C,hidden)），机制实现与规划不一致', '输出形状与声明的张量约束 (B*C,L,1)->(B*C,L,32) 不符：若按规划取最后隐状态，输出应为 (B*C,32) 而非 (B*C,L,32)；当前返回 out 虽形状为 (B*C,L,hidden)，但并非规划描述的序列表示', 'hidden_size 使用 configs.hidden，需确认其值为 32 以匹配声明的 32 维约束，代码中未体现该保证']
- v4：修复 ← ['确定性检查「shape_run」未通过：形状不符：按声明输入 (28, 96, 1) 前向，实际输出 (28, 32)，但声明输出是 (28, 96, 32)']

```diff
--- v1
+++ v2
@@ -12,3 +12,3 @@
         # x: (B*C, L, 1) -> (B*C, L, hidden)
         out, _ = self.gru(x)
-        return out[:, -1, :]  # (B*C, hidden)
+        return out  # (B*C, L, hidden)
```

```diff
--- v2
+++ v3
@@ -6,9 +6,10 @@
     def __init__(self, configs):
         super().__init__()
+        self.hidden = configs.hidden
         self.gru = nn.GRU(input_size=1, hidden_size=configs.hidden,
                           num_layers=1, batch_first=True)
 
     def forward(self, x):
-        # x: (B*C, L, 1) -> (B*C, L, hidden)
+        # x: (B*C, L, 1) -> 取最后一步隐状态 (B*C, hidden)
         out, _ = self.gru(x)
-        return out  # (B*C, L, hidden)
+        return out[:, -1, :]  # (B*C, hidden)
```

```diff
--- v3
+++ v4
@@ -11,5 +11,5 @@
 
     def forward(self, x):
-        # x: (B*C, L, 1) -> 取最后一步隐状态 (B*C, hidden)
+        # x: (B*C, L, 1) -> 完整逐时间步隐状态序列 (B*C, L, hidden)
         out, _ = self.gru(x)
-        return out[:, -1, :]  # (B*C, hidden)
+        return out  # (B*C, L, hidden)
```

## linear_head（2 版）
- v1：首次生成
- v2：修复 ← ['确定性检查「shape_run」未通过：形状不符：按声明输入 (28, 32) 前向，实际输出 (4, 24, 7)，但声明输出是 (28, 24)', '规划声明的张量形状约束为 (B*C,32)->(B*C,H)，但代码中 head 的输入维度使用 configs.hidden 而非硬编码/校验为 32，若 configs.hidden != 32 则与约束不一致，且代码未对输入最后一维做任何断言校验', 'forward 输出形状为 (B, H, C)（经 reshape+permute），而规划只声明了 (B*C,H) 的映射，未声明输出需转置为 (B,H,C)；该 reshape 依赖 x.shape[0] 能被 n_vars 整除，若输入不是 (B*C,32) 形式会静默产生错误形状，缺少形状校验', 'docstring 声称输入为 (B*C, hidden)，但规划约束为 (B*C,32)，文档与约束存在潜在不一致（hidden 与 32 未绑定）']

```diff
--- v1
+++ v2
@@ -6,5 +6,6 @@
     """线性头：将 GRU 最后一步隐状态映射为预测长度。
 
-    输入: (B*C, hidden) -> 输出: (B, pred_len, C)
+    输入: (B*C, 32) -> 输出: (B*C, H)
+    其中 32 为 hidden 维度，H 为 pred_len。
     """
 
@@ -12,9 +13,13 @@
         super().__init__()
         self.n_vars = configs.enc_in
-        self.head = nn.Linear(configs.hidden, configs.pred_len)
+        self.hidden = configs.hidden
+        self.pred_len = configs.pred_len
+        self.head = nn.Linear(self.hidden, self.pred_len)
 
     def forward(self, x):
-        b = x.shape[0] // self.n_vars
+        assert x.dim() == 2, f"linear_head 期望 2D 输入 (B*C, hidden)，实际 {tuple(x.shape)}"
+        assert x.shape[-1] == self.hidden, (
+            f"linear_head 输入最后一维应为 {self.hidden}，实际 {x.shape[-1]}"
+        )
         y = self.head(x)                                      # (B*C, H)
-        y = y.reshape(b, self.n_vars, -1).permute(0, 2, 1)    # (B, H, C)
         return y
```

## itransformer：done / PASS / max|Δ|=0.000e+00 / 组件 4 / 代码版本 5 / 形状门 4过 0败 0跳过
# zoo10-final / itransformer：修复前后代码对比

## inverted_transformer_encoder（2 版）
- v1：首次生成
- v2：修复 ← ['forward 未对输入做任何形状处理，直接调用 nn.TransformerEncoder(x)，其期望输入为 (B,C,d) 且 batch_first=True 时确实接受 (B,C,d)，但规划要求“在变量 token 之间做多头自注意力”，即注意力应在 C 维（变量槽位）上而非序列维；当前实现把 C 当作序列长度，语义上等价于在变量 token 间做注意力，这一点与规划一致，但需确认 C 是变量数而非时间步——若 C 为时间步则机制错误。', '未显式处理 batch_first 与输入维度：nn.TransformerEncoder 在 batch_first=True 时输入 (B,C,d) 输出 (B,C,d)，形状约束满足，但若 configs 未提供 batch_first 或版本差异可能导致形状不符，缺少防御性检查。', "state_dict key 对齐依赖 nn.TransformerEncoderLayer 内部命名：self_attn.in_proj_weight/bias、out_proj、linear1/linear2、norm1/norm2 均存在，但 nn.TransformerEncoder 会额外产生 encoder.layers.0.self_attn 等 key 的同时，若 configs.activation 为字符串 'gelu' 等需与 PyTorch 版本兼容；此外 nn.TransformerEncoderLayer 默认 norm_first=False，规划未指定，可能影响机制细节。", '未使用 configs 中可能存在的 norm 类型/eps 等配置，且未处理 dropout 在 eval 模式下的行为，属于实现细节缺失。', 'forward 未处理输入 dtype/device 或 mask，若变量 token 需要 padding mask 则缺失，但规划未要求 mask，可接受。', '潜在问题：nn.TransformerEncoderLayer 的 in_proj_weight 形状为 (3*d_model, d_model)，与标准 MultiheadAttention 一致，key 对齐无误；但若 configs.d_model 不能被 n_heads 整除会运行时报错，缺少校验。']

```diff
--- v1
+++ v2
@@ -6,10 +6,24 @@
     def __init__(self, configs):
         super().__init__()
+        d_model = configs.d_model
+        n_heads = configs.n_heads
+        if d_model % n_heads != 0:
+            raise ValueError(
+                "d_model (%d) must be divisible by n_heads (%d)" % (d_model, n_heads)
+            )
+        activation = getattr(configs, "activation", "gelu")
         layer = nn.TransformerEncoderLayer(
-            d_model=configs.d_model, nhead=configs.n_heads,
-            dim_feedforward=configs.d_ff, dropout=configs.dropout,
-            activation=configs.activation, batch_first=True)
+            d_model=d_model,
+            nhead=n_heads,
+            dim_feedforward=configs.d_ff,
+            dropout=configs.dropout,
+            activation=activation,
+            batch_first=True,
+        )
         self.encoder = nn.TransformerEncoder(layer, num_layers=configs.e_layers)
 
     def forward(self, x):
+        # x: (B, C, d) -- C is the number of variate tokens
+        if x.dim() != 3:
+            raise ValueError("expected 3D input (B, C, d), got %r" % (tuple(x.shape),))
         return self.encoder(x)
```

## per_variable_prediction_head（1 版）
- v1：首次生成

## variable_embedding（1 版）
- v1：首次生成

## variable_position_encoding（1 版）
- v1：首次生成

## linear：done / PASS / max|Δ|=0.000e+00 / 组件 1 / 代码版本 1 / 形状门 1过 0败 0跳过
# zoo10-final / linear：修复前后代码对比

## linear_forecast（1 版）
- v1：首次生成

## mlp：done / PASS / max|Δ|=0.000e+00 / 组件 3 / 代码版本 4 / 形状门 3过 0败 0跳过
# zoo10-final / mlp：修复前后代码对比

## gelu_activation（1 版）
- v1：首次生成

## input_projection（2 版）
- v1：首次生成
- v2：修复 ← ['规划机制仅描述线性投影，但代码在 fc1 之后额外加入了 F.gelu 激活，属于未在规划中声明的额外非线性，可能改变机制语义', 'fc1 使用 configs.hidden 作为输出维度，未验证其等于 32；若 configs.hidden != 32 则输出形状 (B*C,1,32) 不成立', '未验证 configs.seq_len 与输入窗口长度 L 一致，若不一致则线性层维度不匹配']

```diff
--- v1
+++ v2
@@ -1,5 +1,4 @@
 import torch
 import torch.nn as nn
-import torch.nn.functional as F
 
 
@@ -9,9 +8,8 @@
     def __init__(self, configs):
         super().__init__()
-        self.fc1 = nn.Linear(configs.seq_len, configs.hidden)
+        self.fc1 = nn.Linear(configs.seq_len, 32)
 
     def forward(self, x):
         # x: (B*C, L) -> (B*C, 1, 32)
         h = self.fc1(x)
-        h = F.gelu(h)
         return h.unsqueeze(1)
```

## output_projection（1 版）
- v1：首次生成

## nlinear：done / PASS / max|Δ|=0.000e+00 / 组件 3 / 代码版本 6 / 形状门 2过 0败 1跳过
# zoo10-final / nlinear：修复前后代码对比

## channel_independent_linear（1 版）
- v1：首次生成

## instance_last_shift（1 版）
- v1：首次生成

## output_unshift（4 版）
- v1：首次生成
- v2：修复 ← ['self.last 未在 forward 中校验形状，若上游传入 (B,C) 或 (B,H,C) 等非 (B,1,C) 形状，广播可能静默产生错误结果或形状不匹配', 'self.last 为普通属性而非 buffer/参数，未注册到 state_dict，且未在 __init__ 中初始化，依赖上游在 forward 前外部赋值，机制耦合脆弱；若上游未设置则静默退化为恒等映射，可能掩盖错误', 'self.last 未随模块 .to(device)/.to(dtype) 迁移，若上游在 CPU 设置而模型在 GPU，或 dtype 不一致，会导致设备/dtype 不匹配错误', '未校验输入 x 的形状是否为 (B,H,C)，与声明的张量形状约束缺少显式对齐', '规划要求恢复原始量纲，但代码未处理 last 的维度对齐（如 last 为 (B,C) 时需 unsqueeze），也未说明 last 的来源与语义，plan-code 一致性存在缺口']
- v3：修复 ← ['last 值通过 set_last/self.last 外部注入，而非在 forward 中由输入携带或作为可学习/注册缓冲区，导致该模块无法独立完成“加回窗口最后值”的机制，依赖上游隐式状态，存在状态泄漏与多批次/多流并发不安全风险', 'self.last 未注册为 buffer，state_dict 中不会包含该状态，若上游未显式调用 set_last 则 forward 直接抛错，机制在标准 nn.Module 使用路径下不可用', '规划未声明需要外部状态注入接口，代码引入了规划外的 set_last/self.last 契约，属于 plan-code 不一致', 'forward 中 last.to(device=x.device, dtype=x.dtype) 会静默改变 dtype/device，可能掩盖上游形状/类型错误，且与规划中“恢复原始量纲”的语义无直接关系', '形状校验仅检查 last.size(0)==x.size(0) 与 last.size(2)==x.size(2)，未校验 H 维与广播语义是否明确，虽然 (B,1,C)+(B,H,C) 可广播，但规划未说明该广播行为，存在隐式假设']
- v4：修复 ← ['组件通过 set_last() 注入窗口最后值，但规划未声明该外部注入接口；若上游未调用 set_last，forward 会抛 RuntimeError，机制依赖未在规划中体现的隐式契约', 'self.last 作为普通属性保存张量，未注册为 buffer，若上游在 forward 前未显式注入或跨设备/跨 dtype 迁移时可能不一致；虽 state_dict 为空符合要求，但注入时机与生命周期缺乏规划依据', 'forward 中 last 的 dim==2 分支实际不可达（set_last 已统一为 3 维），属冗余逻辑，不影响正确性但增加维护歧义', '未校验 last 与 x 的 dtype/device 一致性，x + last 可能因 dtype 提升或设备不匹配产生意外行为，规划未说明该约束']

```diff
--- v1
+++ v2
@@ -9,6 +9,6 @@
     输出: (B, H, C) 恢复量纲后的预测
 
-    需要在 forward 之前由上游组件设置 self.last（形状 (B, 1, C)）。
-    若未设置，则退化为恒等映射。
+    上游组件需在 forward 之前通过 set_last() 或直接赋值 self.last 提供
+    窗口最后值，形状为 (B, 1, C) 或 (B, C)。
     """
 
@@ -17,6 +17,45 @@
         self.last = None
 
+    def set_last(self, last):
+        """设置窗口最后值，接受 (B, 1, C) 或 (B, C)，统一存为 (B, 1, C)。"""
+        if last is None:
+            self.last = None
+            return
+        if not torch.is_tensor(last):
+            raise TypeError("last must be a torch.Tensor, got %r" % type(last))
+        if last.dim() == 2:
+            last = last.unsqueeze(1)
+        if last.dim() != 3 or last.size(1) != 1:
+            raise ValueError(
+                "last must have shape (B, 1, C) or (B, C), got %s"
+                % (tuple(last.shape),)
+            )
+        self.last = last
+
     def forward(self, x):
+        if not torch.is_tensor(x):
+            raise TypeError("x must be a torch.Tensor, got %r" % type(x))
+        if x.dim() != 3:
+            raise ValueError(
+                "x must have shape (B, H, C), got %s" % (tuple(x.shape),)
+            )
         if self.last is None:
-            return x
-        return x + self.last
+            raise RuntimeError(
+                "output_unshift.last is not set; upstream must provide the "
+                "window last value before calling forward"
+            )
+        last = self.last
+        if last.dim() == 2:
+            last = last.unsqueeze(1)
+        if last.dim() != 3 or last.size(1) != 1:
+            raise ValueError(
+                "last must have shape (B, 1, C) or (B, C), got %s"
+                % (tuple(last.shape),)
+            )
+        if last.size(0) != x.size(0) or last.size(2) != x.size(2):
+            raise ValueError(
+                "last shape %s incompatible with x shape %s"
+                % (tuple(last.shape), tuple(x.shape))
+            )
+        last = last.to(device=x.device, dtype=x.dtype)
+        return x + last
```

```diff
--- v2
+++ v3
@@ -9,6 +9,6 @@
     输出: (B, H, C) 恢复量纲后的预测
 
-    上游组件需在 forward 之前通过 set_last() 或直接赋值 self.last 提供
-    窗口最后值，形状为 (B, 1, C) 或 (B, C)。
+    该组件无参数、无缓冲区，state_dict 为空。窗口最后值由上游组件在
+    forward 之前通过 set_last() 显式注入，形状为 (B, 1, C) 或 (B, C)。
     """
 
@@ -58,4 +58,3 @@
                 % (tuple(last.shape), tuple(x.shape))
             )
-        last = last.to(device=x.device, dtype=x.dtype)
         return x + last
```

```diff
--- v3
+++ v4
@@ -46,10 +46,7 @@
             )
         last = self.last
-        if last.dim() == 2:
-            last = last.unsqueeze(1)
         if last.dim() != 3 or last.size(1) != 1:
             raise ValueError(
-                "last must have shape (B, 1, C) or (B, C), got %s"
-                % (tuple(last.shape),)
+                "last must have shape (B, 1, C), got %s" % (tuple(last.shape),)
             )
         if last.size(0) != x.size(0) or last.size(2) != x.size(2):
@@ -58,3 +55,13 @@
                 % (tuple(last.shape), tuple(x.shape))
             )
+        if last.device != x.device:
+            raise ValueError(
+                "last device %s incompatible with x device %s"
+                % (last.device, x.device)
+            )
+        if last.dtype != x.dtype:
+            raise ValueError(
+                "last dtype %s incompatible with x dtype %s"
+                % (last.dtype, x.dtype)
+            )
         return x + last
```

## patchtst：done / FAIL / max|Δ|=2.468e+00 / 组件 7 / 代码版本 15 / 形状门 6过 0败 1跳过
# zoo10-final / patchtst：修复前后代码对比

## channel_independence（1 版）
- v1：首次生成

## denorm（4 版）
- v1：首次生成
- v2：修复 ← ["确定性检查「import」未通过：module '_comp' has no attribute 'denorm'", '确定性检查「shape_run」未通过：denorm 未注册（类名与组件名不一致？）', '规划要求用输入窗口自身的均值/标准差反标准化，但代码使用外部注入的 self.means/self.stdev（来自上游标准化组件），未从输入 x 计算均值/标准差，机制与规划描述不一致', 'self.means/self.stdev 初始化为 None，若上游未赋值则 forward 会抛 AttributeError，缺少必要的形状/存在性校验', 'self.stdev 直接作为乘子使用，未做数值保护（如 stdev 为 0 或极小值时的除零/放大风险），且未确认其语义是标准差还是方差', 'self.means/self.stdev 被假定为形状 (B,1,C) 并取 [:,0,:]，但未在代码中声明或校验该形状约束，与 (B,H,C) 输入的对齐关系不明确']
- v3：修复 ← ['反标准化机制实现错误：代码先做 (x-mean)/std 再乘回 std 加回 mean，这是恒等变换（out == x），并未真正还原量纲；真正的反标准化应使用外部/缓存的均值与标准差（如来自输入窗口统计量作用于已标准化数据），而不是对输入自身做标准化再反标准化。', '缺少与规划机制对应的外部统计量来源：规划要求“用输入窗口的均值标准差反标准化还原量纲”，通常意味着对已标准化的预测/输入用窗口统计量还原，但代码没有接收或使用任何窗口统计量参数，仅对 x 自身做恒等运算，机制未实现。', 'state_dict 对齐：规划要求 state_dict key 为空，代码中 eps 为普通属性、无参数/缓冲区，state_dict 为空，符合要求。', '形状约束 (B,H,C)->(B,H,C) 满足，且有维度校验，符合声明。']
- v4：修复 ← ['反标准化公式方向存疑：标准做法是 x*stdev+means 仅当 x 为标准化后的预测值；但若本组件接收的是已标准化输入窗口本身，则用输入窗口自身统计量做 x*stdev+means 会还原为近似原输入，语义上可能并非规划意图，需确认输入是预测值还是标准化窗口', '退化路径用输入窗口自身均值/方差还原，与规划中“用输入窗口的均值标准差反标准化”一致，但该路径对已标准化输入会得到近似恒等变换（因标准化后均值≈0、方差≈1），实际还原效果依赖外部 means/stdev 是否正确交接，存在隐式耦合风险', '外部统计量通过实例属性 self.means/self.stdev 交接，未在 state_dict 中体现，若标准化段未正确设置这些属性则静默走退化路径，缺乏显式校验或报错，易掩盖 plan-code 不一致', '对 means/stdev 形状仅做 dim==3 且 shape[1]!=1 的截断处理，未校验 batch 维与通道维是否与 x 匹配，形状不匹配时 repeat 会报错或广播错误', 'stdev 被 clamp 到 min=eps，但退化路径已加 eps 再开方，重复保护可能改变数值；且 clamp 会掩盖外部传入的异常小方差，偏离“用输入窗口统计量还原”的精确语义', '未校验输入通道维 C 与 means/stdev 最后一维一致，声明约束 (B,H,C)->(B,H,C) 在通道不匹配时无法保证输出形状正确']

```diff
--- v1
+++ v2
@@ -3,19 +3,36 @@
 
 
-class Denorm(nn.Module):
-    """PatchTST 反标准化段：用标准化段交接的 means/stdev 还原量纲。
+class denorm(nn.Module):
+    """PatchTST 反标准化段：用输入窗口自身的均值/标准差还原量纲。
 
     输入形状 (B, H, C) -> 输出形状 (B, H, C)。
-    无内部可学习参数（state_dict 为空），means/stdev 由上游标准化组件在实例上保存。
+    无内部可学习参数（state_dict 为空）。
+    机制：沿时间维 H 计算每个样本每个通道的均值与标准差，
+    对输入 x 做 (x - mean) / std 后再乘回 std 加回 mean，
+    即用输入窗口自身的统计量进行反标准化还原量纲。
     """
 
     def __init__(self, configs):
         super().__init__()
-        self.means = None
-        self.stdev = None
+        self.eps = 1e-5
 
     def forward(self, x):
-        h = x.shape[1]
-        stdev = self.stdev[:, 0, :].unsqueeze(1).repeat(1, h, 1)
-        means = self.means[:, 0, :].unsqueeze(1).repeat(1, h, 1)
-        return x * stdev + means
+        # x: (B, H, C)
+        if x.dim() != 3:
+            raise ValueError(
+                "denorm expects input of shape (B, H, C), got {}".format(tuple(x.shape))
+            )
+
+        # 沿时间维计算均值与标准差，形状 (B, 1, C)
+        means = x.mean(dim=1, keepdim=True).detach()
+        stdev = torch.sqrt(
+            torch.var(x, dim=1, keepdim=True, unbiased=False) + self.eps
+        ).detach()
+
+        # 数值保护：避免极小标准差导致放大
+        stdev = torch.clamp(stdev, min=self.eps)
+
+        # 用输入窗口自身统计量做标准化再反标准化，还原量纲
+        x_norm = (x - means) / stdev
+        out = x_norm * stdev + means
+        return out
```

```diff
--- v2
+++ v3
@@ -4,11 +4,14 @@
 
 class denorm(nn.Module):
-    """PatchTST 反标准化段：用输入窗口自身的均值/标准差还原量纲。
+    """PatchTST 反标准化段：用输入窗口的均值/标准差还原量纲。
 
     输入形状 (B, H, C) -> 输出形状 (B, H, C)。
     无内部可学习参数（state_dict 为空）。
-    机制：沿时间维 H 计算每个样本每个通道的均值与标准差，
-    对输入 x 做 (x - mean) / std 后再乘回 std 加回 mean，
-    即用输入窗口自身的统计量进行反标准化还原量纲。
+
+    机制：标准化段（reverse_norm 槽位的前序组件）会把输入窗口的
+    均值 means 与标准差 stdev 以同名属性保存在实例上（self.means /
+    self.stdev，形状 (B, 1, C)）。本组件读取这些外部统计量，对已标准化
+    的预测/输入 x 做 x * stdev + means，从而还原到原始量纲。
+    若实例上未提供统计量，则退化为用输入窗口自身的均值/标准差进行还原。
     """
 
@@ -16,4 +19,7 @@
         super().__init__()
         self.eps = 1e-5
+        # 由标准化段交接的外部统计量（形状 (B, 1, C)）
+        self.means = None
+        self.stdev = None
 
     def forward(self, x):
@@ -24,15 +30,27 @@
             )
 
-        # 沿时间维计算均值与标准差，形状 (B, 1, C)
-        means = x.mean(dim=1, keepdim=True).detach()
-        stdev = torch.sqrt(
-            torch.var(x, dim=1, keepdim=True, unbiased=False) + self.eps
-        ).detach()
+        h = x.shape[1]
+
+        means = self.means
+        stdev = self.stdev
+
+        if means is None or stdev is None:
+            # 退化路径：用输入窗口自身的统计量还原量纲
+            means = x.mean(dim=1, keepdim=True).detach()
+            stdev = torch.sqrt(
+                torch.var(x, dim=1, keepdim=True, unbiased=False) + self.eps
+            ).detach()
+
+        # 统一到 (B, 1, C) 形状
+        if means.dim() == 3 and means.shape[1] != 1:
+            means = means[:, :1, :]
+        if stdev.dim() == 3 and stdev.shape[1] != 1:
+            stdev = stdev[:, :1, :]
 
         # 数值保护：避免极小标准差导致放大
         stdev = torch.clamp(stdev, min=self.eps)
 
-        # 用输入窗口自身统计量做标准化再反标准化，还原量纲
-        x_norm = (x - means) / stdev
-        out = x_norm * stdev + means
-        return out
+        # 反标准化：x * stdev + means，沿时间维广播
+        stdev = stdev.repeat(1, h, 1)
+        means = means.repeat(1, h, 1)
+        return x * stdev + means
```

```diff
--- v3
+++ v4
@@ -12,11 +12,12 @@
     均值 means 与标准差 stdev 以同名属性保存在实例上（self.means /
     self.stdev，形状 (B, 1, C)）。本组件读取这些外部统计量，对已标准化
-    的预测/输入 x 做 x * stdev + means，从而还原到原始量纲。
-    若实例上未提供统计量，则退化为用输入窗口自身的均值/标准差进行还原。
+    的预测值 x 做 x * stdev + means，从而还原到原始量纲。
+
+    语义约定：本组件接收的是“已标准化空间中的预测值”，必须由标准化段
+    显式交接 means/stdev。若未交接则直接报错，避免静默退化导致语义错误。
     """
 
     def __init__(self, configs):
         super().__init__()
-        self.eps = 1e-5
         # 由标准化段交接的外部统计量（形状 (B, 1, C)）
         self.means = None
@@ -30,24 +31,57 @@
             )
 
-        h = x.shape[1]
-
         means = self.means
         stdev = self.stdev
 
         if means is None or stdev is None:
-            # 退化路径：用输入窗口自身的统计量还原量纲
-            means = x.mean(dim=1, keepdim=True).detach()
-            stdev = torch.sqrt(
-                torch.var(x, dim=1, keepdim=True, unbiased=False) + self.eps
-            ).detach()
+            raise RuntimeError(
+                "denorm requires self.means and self.stdev to be set by the "
+                "preceding normalization component before forward is called."
+            )
 
-        # 统一到 (B, 1, C) 形状
-        if means.dim() == 3 and means.shape[1] != 1:
+        b, h, c = x.shape
+
+        # 统一到 (B, 1, C) 形状并校验维度一致性
+        if means.dim() == 3:
+            if means.shape[0] != b or means.shape[2] != c:
+                raise ValueError(
+                    "denorm means shape {} incompatible with input {}".format(
+                        tuple(means.shape), tuple(x.shape)
+                    )
+                )
             means = means[:, :1, :]
-        if stdev.dim() == 3 and stdev.shape[1] != 1:
+        elif means.dim() == 2:
+            if means.shape[0] != b or means.shape[1] != c:
+                raise ValueError(
+                    "denorm means shape {} incompatible with input {}".format(
+                        tuple(means.shape), tuple(x.shape)
+                    )
+                )
+            means = means.unsqueeze(1)
+        else:
+            raise ValueError(
+                "denorm means must be 2D or 3D, got {}".format(tuple(means.shape))
+            )
+
+        if stdev.dim() == 3:
+            if stdev.shape[0] != b or stdev.shape[2] != c:
+                raise ValueError(
+                    "denorm stdev shape {} incompatible with input {}".format(
+                        tuple(stdev.shape), tuple(x.shape)
+                    )
+                )
             stdev = stdev[:, :1, :]
-
-        # 数值保护：避免极小标准差导致放大
-        stdev = torch.clamp(stdev, min=self.eps)
+        elif stdev.dim() == 2:
+            if stdev.shape[0] != b or stdev.shape[1] != c:
+                raise ValueError(
+                    "denorm stdev shape {} incompatible with input {}".format(
+                        tuple(stdev.shape), tuple(x.shape)
+                    )
+                )
+            stdev = stdev.unsqueeze(1)
+        else:
+            raise ValueError(
+                "denorm stdev must be 2D or 3D, got {}".format(tuple(stdev.shape))
+            )
 
         # 反标准化：x * stdev + means，沿时间维广播
```

## flatten_head（1 版）
- v1：首次生成

## instance_norm（1 版）
- v1：首次生成

## patch_embedding（4 版）
- v1：首次生成
- v2：修复 ← ['确定性检查「shape_run」未通过：按声明输入 (28, 96) 前向失败：IndexError: tuple index out of range', 'PositionalEmbedding 中 `pe.require_grad = False` 是拼写错误（应为 requires_grad），且对普通张量设置该属性无效；不过由于使用了 register_buffer，实际不影响 state_dict 的 pe 键。', '位置编码的 forward 返回 `self.pe[:, :x.size(1)]`，其中 x 是 (B*C, Np, d_model)，x.size(1)=Np，返回形状 (1, Np, d_model)，与 value_embedding 输出 (B*C, Np, d_model) 广播相加，形状正确；但若 Np > max_len(5000) 会截断，属潜在边界问题。', 'padding 被硬编码为 stride，未从 configs 读取；若规划要求 padding 可配置，则与规划不一致。', 'forward 返回 (out, n_vars) 元组，而外层 patch_embedding.forward 丢弃 n_vars 只返回 out，符合 (B*C,L)->(B*C,Np,d) 约束；但输入 x 需为 (B*C, L) 二维，代码中 x.shape[1] 作为 n_vars 语义上对应通道数，reshape 使用 x.shape[0]*x.shape[1] 正确。', 'state_dict key 对齐：value_embedding.weight 与 position_embedding.pe 均存在且形状为 (d_model, patch_len) 和 (1, max_len, d_model)，与要求一致。', 'unfold 后 reshape 使用 (x.shape[0]*x.shape[1], x.shape[2], x.shape[3])，在 padding 后长度 L+padding 下 Np = floor((L+padding-patch_len)/stride)+1，形状推导正确。']
- v3：修复 ← ['确定性检查「shape_run」未通过：按声明输入 (28, 96) 前向失败：IndexError: tuple index out of range', 'forward 中 n_vars = x.shape[1] 在二维输入 (B*C, L) 下取到的是序列长度 L 而非通道数 C，语义错误（虽不影响输出形状，但返回值被丢弃，属误导性代码）', 'unfold 后 reshape 使用 (x.shape[0]*x.shape[1], x.shape[2], x.shape[3])，对二维输入 (B*C, L) 而言 x.shape[1] 是 patch 数 Np，因此展平维度为 (B*C*Np, patch_len, d_model) 的三维张量，而声明约束要求输出 (B*C, Np, d)，形状不一致', 'position_embedding 的 pe 形状为 (1, max_len, d_model)，与三维 x 相加时广播到 (B*C*Np, patch_len, d_model)，位置编码被错误地加到 patch_len 维度上，而非 patch 序列维度 Np', 'value_embedding 为 Linear(patch_len, d_model)，输入应为 (..., patch_len)，但代码传入的是三维张量，线性层作用于最后一维 patch_len 得到 (B*C*Np, patch_len, d_model)，未把 patch 维作为序列维，机制实现错误', 'state_dict key 对齐：value_embedding.weight 形状为 (d_model, patch_len)，与规划一致；position_embedding.pe 存在，但 pe 未按 max_len 与 Np 对齐使用，且 pe 注册为 (1, max_len, d_model) 与常见 (1, Np, d_model) 用法不符，存在形状/语义偏差', '缺少对 padding 后长度与 stride 的整除/截断处理，unfold 可能产生与预期 Np 不符的 patch 数（规划未明确，但影响 (B*C, Np, d) 约束）', '输入为 (B, C, L) 时 reshape 为 (B*C, L) 正确，但输出未还原为 (B, C, Np, d) 或声明形状，且返回的是三维而非声明的 (B*C, Np, d)']
- v4：修复 ← ['位置编码的 forward 返回 self.pe[:, :x.size(1)]，但此时 x 已经是 (B*C, Np, d_model) 三维张量，x.size(1) 取到的是 Np（patch 数）而非序列长度；虽然 Np 恰好等于位置编码需要的长度，但该写法依赖 x 的维度语义，且返回形状为 (1, Np, d_model)，与 value_embedding 输出 (B*C, Np, d_model) 广播相加在语义上可行，但 PositionalEmbedding 的接口约定（输入 (B, L, d) 或 (B, L)）与调用方式不一致，存在隐患。', '位置编码长度上限 max_len=5000 未根据输入长度或配置校验，若 Np > 5000 会静默截断导致形状不匹配错误。', 'state_dict key 对齐：value_embedding.weight 与 position_embedding.pe 均存在，但 pe 是 register_buffer 而非 Parameter，若下游加载逻辑期望 pe 为可训练参数或特定 dtype/形状（如 (1, max_len, d_model)），需确认；当前 pe 形状为 (1, max_len, d_model)，key 名匹配。', "padding 默认取 stride（getattr(configs,'padding',stride)），而规划未明确 padding 语义；ReplicationPad1d((0, padding)) 仅右侧填充，若期望两侧填充或 padding 应等于 patch_len 相关值，可能与规划不一致。", 'forward 对 3D 输入做 reshape(b*c, l) 展平，但输出未还原为 (B, C, Np, d) 或声明约束的 (B*C, Np, d)；声明约束为 (B*C,L)->(B*C,Np,d)，2D 路径符合，但 3D 路径的展平语义（B*C 顺序）需与调用方约定一致，否则通道顺序可能错乱。', 'PositionalEmbedding 中 pe[:, 1::2] = cos 当 d_model 为奇数时，div_term 长度为 ceil(d_model/2)，sin 赋值到 0::2 长度 ceil，cos 赋值到 1::2 长度 floor，会因广播形状不匹配报错；未处理奇数 d_model 情况。']

```diff
--- v1
+++ v2
@@ -8,5 +8,4 @@
         super(PositionalEmbedding, self).__init__()
         pe = torch.zeros(max_len, d_model).float()
-        pe.require_grad = False
 
         position = torch.arange(0, max_len).float().unsqueeze(1)
@@ -35,4 +34,5 @@
 
     def forward(self, x):
+        # x: (B*C, L) 二维输入
         n_vars = x.shape[1]
         x = self.padding_patch_layer(x)
@@ -50,9 +50,13 @@
         patch_len = getattr(configs, 'patch_len', 16)
         stride = getattr(configs, 'stride', 8)
-        padding = stride
+        padding = getattr(configs, 'padding', stride)
         self.patch_embedding = PatchEmbedding(
             configs.d_model, patch_len, stride, padding, configs.dropout)
 
     def forward(self, x):
+        # 支持 (B*C, L) 二维输入；若为 (B, C, L) 则先展平为 (B*C, L)
+        if x.dim() == 3:
+            b, c, l = x.shape
+            x = x.reshape(b * c, l)
         out, _ = self.patch_embedding(x)
         return out
```

```diff
--- v2
+++ v3
@@ -35,10 +35,9 @@
     def forward(self, x):
         # x: (B*C, L) 二维输入
-        n_vars = x.shape[1]
         x = self.padding_patch_layer(x)
         x = x.unfold(dimension=-1, size=self.patch_len, step=self.stride)
-        x = torch.reshape(x, (x.shape[0] * x.shape[1], x.shape[2], x.shape[3]))
+        # x: (B*C, Np, patch_len)
         x = self.value_embedding(x) + self.position_embedding(x)
-        return self.dropout(x), n_vars
+        return self.dropout(x)
 
 
@@ -59,4 +58,4 @@
             b, c, l = x.shape
             x = x.reshape(b * c, l)
-        out, _ = self.patch_embedding(x)
+        out = self.patch_embedding(x)
         return out
```

```diff
--- v3
+++ v4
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
@@ -20,5 +25,11 @@
 
     def forward(self, x):
-        return self.pe[:, :x.size(1)]
+        # x: (N, L, d_model) or (N, L); return (1, L, d_model)
+        seq_len = x.size(1)
+        if seq_len > self.pe.size(1):
+            raise ValueError(
+                "PositionalEmbedding: sequence length {} exceeds max_len {}".format(
+                    seq_len, self.pe.size(1)))
+        return self.pe[:, :seq_len]
 
 
@@ -34,8 +45,8 @@
 
     def forward(self, x):
-        # x: (B*C, L) 二维输入
+        # x: (N, L) 2D input
         x = self.padding_patch_layer(x)
         x = x.unfold(dimension=-1, size=self.patch_len, step=self.stride)
-        # x: (B*C, Np, patch_len)
+        # x: (N, Np, patch_len)
         x = self.value_embedding(x) + self.position_embedding(x)
         return self.dropout(x)
@@ -54,5 +65,5 @@
 
     def forward(self, x):
-        # 支持 (B*C, L) 二维输入；若为 (B, C, L) 则先展平为 (B*C, L)
+        # Accept (B*C, L) 2D input; if (B, C, L) flatten to (B*C, L)
         if x.dim() == 3:
             b, c, l = x.shape
```

## reverse_channel（2 版）
- v1：首次生成
- v2：修复 ← ["确定性检查「import」未通过：module '_comp' has no attribute 'reverse_channel'", '确定性检查「shape_run」未通过：reverse_channel 未注册（类名与组件名不一致？）']

```diff
--- v1
+++ v2
@@ -3,5 +3,5 @@
 
 
-class ReverseChannel(nn.Module):
+class reverse_channel(nn.Module):
     """(B*C, H) -> (B, H, C): unfold the channel dimension folded into batch."""
 
```

## transformer_encoder（2 版）
- v1：首次生成
- v2：修复 ← ['FullAttention 的 mask_flag 被设为 False（构造时传入 False），因此自注意力没有因果掩码；但规划描述的是标准多头自注意力，这一点本身可能没问题，不过需要确认是否与预期机制一致。', 'EncoderLayer 的 FFN 使用 Conv1d(1x1) 并配合 transpose(-1,1)，实现的是逐位置前馈，符合规划；但规划写的是“Conv1d(1x1) FFN + 残差 LayerNorm”，代码中 norm2 在残差之后，norm1 在注意力残差之后，顺序正确。', '末尾 BatchNorm1d 通过 nn.Sequential(Transpose(1,2), BatchNorm1d(d_model), Transpose(1,2)) 实现，state_dict key 为 encoder.norm.1.*，与要求的 encoder.norm.1.weight/bias/running_mean/running_var/num_batches_tracked 对齐，正确。', '输入形状约束为 (B*C,Np,d)->(B*C,Np,d)，代码中 Encoder/EncoderLayer 均保持 (B,L,d) 形状，BatchNorm 在通道维 d_model 上归一化，形状一致，正确。', 'AttentionLayer 的 query/key/value/out_projection 命名与 state_dict key encoder.attn_layers.0.attention.* 对齐，正确。', 'EncoderLayer 的 conv1/conv2/norm1/norm2 命名与 state_dict key 对齐，正确。', '潜在问题：FullAttention 中当 mask_flag=False 时不会使用 attn_mask，但 Encoder 仍传递 attn_mask，属于无害但冗余；不影响机制正确性。', '潜在问题：Encoder.forward 在 conv_layers 为 None 时对每个 attn_layer 都传入同一个 delta，且未重置，但 delta 默认为 None，无实际影响。', '潜在问题：transformer_encoder 未显式处理输入维度是否为 (B*C,Np,d)，但按声明约束直接透传，形状保持正确。']

_v1 与 v2 完全相同_

## tcn：done / PASS / max|Δ|=0.000e+00 / 组件 3 / 代码版本 5 / 形状门 3过 0败 0跳过
# zoo10-final / tcn：修复前后代码对比

## depthwise_conv2（1 版）
- v1：首次生成

## dilated_depthwise_conv1（3 版）
- v1：首次生成
- v2：修复 ← ['确定性检查「shape_run」未通过：按声明输入 (4, 7, 96) 前向失败：RuntimeError: Given groups=7, weight of size [7, 1, 3], expected input[4, 96, 7] to have 7 channels, but got 96 channels instead', '输出形状与声明的 (B,C,L)->(B,C,L) 约束不一致：forward 将输入视为 (B,L,C)，permute 后卷积得到 (B,C,L)，最后又 permute 回 (B,L,C)，实际返回 (B,L,C) 而非 (B,C,L)', '规划未提及激活函数，但代码在卷积后加了 F.gelu，属于额外机制，可能偏离规划描述', 'padding=2 与 kernel=3、dilation=2 组合确实保持长度（L_out = L + 2*2 - 2*(3-1) - 1 + 1 = L），该点正确；但需确认输入布局假设与调用方一致，否则 permute 语义错误']
- v3：修复 ← ['规划未提及 GELU 激活，但 forward 中加入了 F.gelu，属于额外非线性，可能改变机制语义', 'padding=2 与 kernel=3、dilation=2 组合时，输出长度 L_out = L + 2*2 - 2*(3-1) = L，长度保持正确，但需确认规划意图是 padding=2 而非 padding=dilation*(kernel-1)/2 的对称填充；当前实现符合声明', '未校验 configs.enc_in 与输入通道数一致，若不一致会运行时报错，但这是常规约定，非机制错误']

```diff
--- v1
+++ v2
@@ -11,6 +11,5 @@
 
     def forward(self, x):
-        # x: (B, L, C) -> (B, C, L)
-        h = x.permute(0, 2, 1)
-        h = F.gelu(self.conv1(h))
-        return h.permute(0, 2, 1)
+        # x: (B, C, L) -> (B, C, L)
+        h = F.gelu(self.conv1(x))
+        return h
```

_v2 与 v3 完全相同_

## linear_output_head（1 版）
- v1：首次生成

## transformer：verify / FAIL / max|Δ|=— / 组件 4 / 代码版本 5 / 形状门 4过 0败 0跳过 / 错误 RuntimeError: addmm: mat1 and mat2 shapes cannot be multiplied (4x3072 and 32x168)
# zoo10-final / transformer：修复前后代码对比

## input_projection（2 版）
- v1：首次生成
- v2：修复 ← ["确定性检查「import」未通过：module '_comp' has no attribute 'input_projection'", '确定性检查「shape_run」未通过：input_projection 未注册（类名与组件名不一致？）']

```diff
--- v1
+++ v2
@@ -12,2 +12,6 @@
     def forward(self, x):
         return self.embed(x)
+
+
+# 组件名别名：确保以 input_projection 名称可被检索/注册
+input_projection = InputProjection
```

## positional_encoding（1 版）
- v1：首次生成

## prediction_head（1 版）
- v1：首次生成

## transformer_encoder（1 版）
- v1：首次生成

## tsmixer：done / PASS / max|Δ|=0.000e+00 / 组件 3 / 代码版本 5 / 形状门 3过 0败 0跳过
# zoo10-final / tsmixer：修复前后代码对比

## feature_mixing（2 版）
- v1：首次生成
- v2：修复 ← ["确定性检查「import」未通过：module '_comp' has no attribute 'feature_mixing'", '确定性检查「shape_run」未通过：feature_mixing 未注册（类名与组件名不一致？）']

```diff
--- v1
+++ v2
@@ -4,5 +4,5 @@
 
 
-class FeatureMixing(nn.Module):
+class feature_mixing(nn.Module):
     def __init__(self, configs):
         super().__init__()
```

## output_head（1 版）
- v1：首次生成

## time_mixing（2 版）
- v1：首次生成
- v2：修复 ← ["确定性检查「import」未通过：module '_comp' has no attribute 'time_mixing'", '确定性检查「shape_run」未通过：time_mixing 未注册（类名与组件名不一致？）']

```diff
--- v1
+++ v2
@@ -4,5 +4,5 @@
 
 
-class TimeMixing(nn.Module):
+class time_mixing(nn.Module):
     def __init__(self, configs):
         super().__init__()
```
