# 10 个时序模型的拆解对比报告（最终版：阶段二形状检查 + 全过程记录）

> 框架：本仓库 `framework/`（论文 TSCOMP 三阶段：提案 → 实现 → 装配验证）
> 判据：端到端 `torch.allclose(atol=1e-5, rtol=1e-4)`，max|Δ| 为同一输入下两模型输出的最大绝对误差
> 统一配置：`seq_len=96, pred_len=24, enc_in=7`，隐维 `d_model=32`
> 代码：`zoo/`（模型库、参考拆解、通用装配器、LLM 驱动），产物：`zoo/results/`
> 本轮 run：`zoo/runs/zoo10-final`（10 模型），真实 DeepSeek

## 0. 结论摘要

| 维度 | 结果 |
|---|---|
| 参考拆解（人工组件） | **10/10 精确等价**，全部 maxΔ = 0，参数量与原模型逐位一致 |
| LLM agent 三阶段拆解 | **6/10 精确等价**（Linear、NLinear、MLP、TCN、iTransformer、TSMixer），上轮 4/10 |
| 阶段二形状检查 | **33 过 / 0 败 / 3 跳过**（跳过的是 `denorm` 一类需要外部状态的组件）→ 上轮「组件实际输出形状 ≠ 声明形状」这类错误已被前移并修掉 |
| 全过程记录 | 10 模型共 **62 版组件代码、439 条事件、165 次 LLM 往返回执、20 次分段表尝试**；原生实验另存 17 版代码 / 102 条事件 |
| 成本 | 165 次调用、416k input token、前缀缓存命中 78.6%、总耗时 223s |

一句话：**按声明形状跑一遍的检查把「组件形状写错」这一类错误消灭了，通过率从 4/10 提到 6/10；剩下 4 个失败都不在组件形状，而在装配语义（并行分支、`reshape -1` 替代索引切片）与权重读取顺序（展平维序）——静态检查全过仍不等于拆解正确。**

## 1. 实验设置

两条对照线，用同一套装配器与同一份判据：

- **参考拆解**：每个模型人工写组件 + 装配分段表 + 权重映射（`zoo/decomp/<model>.py`），灌原模型权重后比数值。这条线检验「框架能不能表达这个模型」。
- **LLM 拆解**：真实 DeepSeek 调用，阶段一读源码出提案（含 weight_keys 划分），阶段二生成组件代码 + 装配分段表，再按 LLM 自己产出的东西装配、灌权重、比数值（`zoo/run_llm.py`）。这条线检验「agent 能不能拆对」。

本轮在阶段二加了两样东西：

- **按声明形状跑一遍的检查** `framework/shape_probe.py`：按组件声明的输入形状造一个示例输入张量，实例化后真跑一遍 `forward`，比对输出形状与数值有限性；失败详情进入修复闭环。原先只有语法 / 导入 / 注册三项静态检查。
- **全过程记录** `framework/runlog.py`：每次 run 一个目录，事件流 + 每一版代码 + 每次 LLM 往返 + 每轮分段表尝试都落盘；`zoo/compare_runs.py` 负责跨 run / 跨版本的代码 diff。`zoo/run_llm.py` 与 `decompose_llm.py` 两个入口都已接入。

实验设置全貌：

```mermaid
flowchart TD
    A[参考拆解（人工组件）<br/>人工组件 + 装配分段表 + 权重映射] --> C[同一套装配器 zoo/runner.py<br/>灌原模型权重，逐位对齐参数]
    B[LLM 拆解（真实 DeepSeek）<br/>阶段一提案 → 阶段二组件 + 分段表] --> C
    C --> D[同一份判据：端到端 allclose<br/>maxΔ 与 atol=1e-5 / rtol=1e-4]
    D --> E[按声明形状跑一遍（阶段二）<br/>示例输入张量真跑 forward，比输出形状]
    D --> F[全过程记录<br/>每版代码 + 每次 LLM 往返 + 每轮分段表]
```

模型选择（都是长程预测里结构简单、机制有代表性的一批）：

| 家族 | 模型 | 核心机制 |
|---|---|---|
| 线性 | Linear / NLinear / DLinear | 直接线性 / 减最后值再线性 / 趋势季节分解双线性 |
| MLP | MLP / TSMixer | 两层全连接 / 时间混合 + 通道混合 |
| 循环·卷积 | GRU / TCN | 循环编码 / 深度可分离膨胀卷积 |
| Transformer | Transformer / iTransformer / PatchTST | 通道混合注意力 / 变量当 token / patch token |

## 2. 参考拆解结果（10/10 精确等价）

| 模型 | 组件 | 纯形状变换段 | 参数量（组件/原模型） | maxΔ | 判据 |
|---|---:|---:|---|---:|---|
| Linear | 1 | 2 | 2,328 / 2,328 | 0.0 | PASS |
| NLinear | 3 | 0 | 2,328 / 2,328 | 0.0 | PASS |
| DLinear | 3 | 0 | 4,656 / 4,656 | 0.0 | PASS |
| MLP | 1 | 0 | 3,896 / 3,896 | 0.0 | PASS |
| GRU | 3 | 0 | 4,152 / 4,152 | 0.0 | PASS |
| TCN | 2 | 0 | 2,384 / 2,384 | 0.0 | PASS |
| Transformer | 3 | 0 | 17,416 / 17,416 | 0.0 | PASS |
| iTransformer | 3 | 0 | 12,664 / 12,664 | 0.0 | PASS |
| TSMixer | 3 | 0 | 9,087 / 9,087 | 0.0 | PASS |
| PatchTST | 6 | 2 | 18,360 / 18,360 | 0.0 | PASS |

几个值得注意的拆法：

- **Linear 只有 1 个组件**：整个模型就是一个 L→H 线性映射，两段 permute 是纯形状变换段。组件数本身不是拆解质量的指标。
- **DLinear 用了跨段状态总线**：分解组件输出趋势、把季节分量挂到实例属性；趋势头给出趋势预测；季节头消费两者并相加。并行分支 + 相加在线性装配链里只能这样表达。
- **NLinear 是「减法—预测—加回」**：最后值平移、线性、加回，状态总线上传一个 `last`。
- **GRU / TCN 的通道折叠**：把 C 折进 batch（B*C）后逐通道独立处理，再展开回来；折叠/展开是独立槽位组件，不是纯形状变换段。

## 3. LLM agent 拆解结果（6/10 精确等价）

先给每个模型一条「拆解后的完整链路」——从输入 `(B,L,C)` 开始，按分段表顺序串起**每一个段**（组件 + 纯形状变换段），一直到最终输出 `(B,H,C)`。方括号 `[…]` 是纯形状变换段（只改形状、不算数值），`组件名` 是真正做计算的组件；形状来自阶段二分段表的形状约束声明。PASS/FAIL 见下方汇总表。

**Linear**（PASS）
- 链路：`(B,L,C)` → [input_layout · permute] → `(B,C,L)` → `linear_forecast` 组件 → `(B,H,C)`
- 原模型：`permute` → `nn.Linear(seq→pred)` → 输出

**MLP**（PASS）
- 链路：`(B,L,C)` → [input_permute · permute+reshape] → `(B*C,L)` → `input_projection` 组件 `(B*C,L)→(B*C,1,32)` → `gelu_activation` 组件 `(B*C,1,32)→(B*C,1,32)` → `output_projection` 组件 `(B*C,1,32)→(B*C,1,24)` → [output_reshape · reshape+permute] → `(B,H,C)`
- 原模型：`nn.Linear(seq→hidden)` → `GELU` → `nn.Linear(hidden→pred)`

**NLinear**（PASS）
- 链路：`(B,L,C)` → `instance_last_shift` 组件（产出 `last`）`(B,L,C)→(B,L,C)` → [channel_fold · permute+reshape] → `(B*C,L)` → `channel_independent_linear` 组件 `(B*C,L)→(B*C,H)` → [channel_unfold · reshape+permute] → `(B,H,C)` → `output_unshift` 组件（读 `last`）`(B,H,C)→(B,H,C)`
- 原模型：`x - 最后值`（去基线）→ `nn.Linear(seq→pred)` → 加回基线

**DLinear**（FAIL）
- 链路：`(B,L,C)` → `series_decomposition` 组件 `(B,L,C)→(B,L,C)`（分解出趋势 + 季节）→ 两路并行 `trend_linear_head` / `seasonal_linear_head` 各 `(B*C,L)→(B*C,H)` → `dual_branch_sum` 组件 `(B*C,H)→(B*C,H)` → [reshape+permute 还原] → `(B,H,C)`
- 原模型：`SeriesDecomp` 分解成趋势 + 季节 → 两路各自 `nn.Linear(seq→pred)` → 相加

**GRU**（FAIL）
- 链路：`(B,L,C)` → `channel_independence` 组件 `(B,L,C)→(B*C,L)` → [unsqueeze_last_dim · reshape] → `(B*C,L,1)` → `gru_encoder` 组件 `(B*C,L,1)→(B*C,L,32)` → [last_timestep · reshape，✗ 应切片却全展平] → `linear_head` 组件 `(B*C,32)→(B*C,H)` → `channel_restore` 组件 `(B*C,H)→(B,H,C)`
- 原模型：通道折叠 → `nn.GRU` → 取最后时刻（索引切片）→ `nn.Linear(hidden→pred)`

**TCN**（PASS）
- 链路：`(B,L,C)` → [input_permute · permute] → `(B,C,L)` → `dilated_depthwise_conv1` 组件 `(B,C,L)→(B,C,L)` → `depthwise_conv2` 组件 `(B,C,L)→(B,C,L)` → `linear_output_head` 组件 `(B,C,L)→(B,H,C)`
- 原模型：`Conv1d`（膨胀）→ `GELU` → `Conv1d` → `GELU` → `nn.Linear(seq→pred)`

**Transformer**（FAIL）
- 链路：`(B,L,C)` → `input_projection` 组件 `(B,L,C)→(B,L,d)` → `positional_encoding` 组件 `(B,L,d)→(B,L,d)` → `transformer_encoder` 组件 `(B,L,d)→(B,L,d)` → [last_timestep · reshape，✗ 应切片却全展平] → `prediction_head` 组件 `(B,d)→(B,H,C)`
- 原模型：`embed + 位置编码` → `TransformerEncoder` → 取最后时刻（索引切片）→ `nn.Linear(d→pred×C)`

**iTransformer**（PASS）
- 链路：`(B,L,C)` → `variable_embedding` 组件 `(B,L,C)→(B,C,d)` → `variable_position_encoding` 组件 `(B,C,d)→(B,C,d)` → `inverted_transformer_encoder` 组件 `(B,C,d)→(B,C,d)` → `per_variable_prediction_head` 组件 `(B,C,d)→(B,H,C)`
- 原模型：`embed + 位置编码`（变量级，`(B,C,d)`）→ `TransformerEncoder` → `nn.Linear(d→pred)`

**TSMixer**（PASS）
- 链路：`(B,L,C)` → `time_mixing` 组件 `(B,L,C)→(B,L,C)` → `feature_mixing` 组件 `(B,L,C)→(B,L,C)` → `output_head` 组件 `(B,L,C)→(B,H,C)`
- 原模型：时间维 MLP 混合 + 残差 → 通道维 MLP 混合 + 残差 → `nn.Linear(seq→pred)`

**PatchTST**（FAIL，zoo 配置）
- 链路：`(B,L,C)` → `instance_norm` 组件（产出 `means/stdev`）`(B,L,C)→(B,L,C)` → `channel_independence` 组件 `(B,L,C)→(B*C,L)` → `patch_embedding` 组件 `(B*C,L)→(B*C,Np,d)` → `transformer_encoder` 组件 `(B*C,Np,d)→(B*C,Np,d)` → [encoder_output_reshape · permute，✗ 维序错] → `flatten_head` 组件 `(B*C,Np,d)→(B*C,H)`（✗ 展平维序错）→ `reverse_channel` 组件 `(B*C,H)→(B,H,C)` → `denorm` 组件（读 `means/stdev`）`(B,H,C)→(B,H,C)`
- 原模型：`instance_norm` → 通道折叠 → `patch_embedding` → `TransformerEncoder` → `permute` 换维序 + `FlattenHead` 展平 → 反折叠 → `denorm`

| 模型 | 走到哪一步 | 形状检查 过/败/跳 | 代码版本 | maxΔ | 结果 | 直接原因 |
|---|---|---:|---:|---:|---|---|
| Linear | 验证完成 | 1/0/0 | 1 | 0.0 | **PASS** | — |
| MLP | 验证完成 | 3/0/0 | 4 | 0.0 | **PASS** | 上轮漏写通道折叠段，本轮按声明形状检查 + 修复闭环补齐 |
| NLinear | 验证完成 | 2/0/1 | 6 | 0.0 | **PASS** | — |
| TCN | 验证完成 | 3/0/0 | 5 | 0.0 | **PASS** | — |
| iTransformer | 验证完成 | 4/0/0 | 5 | 0.0 | **PASS** | 上轮分段表改写了组件声明输入形状，本轮逐字复制 |
| TSMixer | 验证完成 | 3/0/0 | 5 | 0.0 | **PASS** | — |
| DLinear | 装配分段表 | 3/0/1 | 8 | — | FAIL | 并行两路 + 相加无法用线性链表达；重试 5 轮仍卡在形状衔接断裂 + 未声明 `consumes` |
| GRU | 装配后前向 | 4/0/0 | 8 | — | FAIL | `last_timestep` 用 `reshape [B*C,-1]` 替代索引切片取最后时刻，展平成 3072 维 |
| Transformer | 装配后前向 | 4/0/0 | 5 | — | FAIL | 同一根因：`reshape [B,-1]`，`4x3072` 与 `32x168` 无法相乘 |
| PatchTST（zoo 配置） | 验证完成 | 6/0/1 | 15 | 2.47 | FAIL | `flatten_head` 展平维序 `Np·d` vs 原模型 `d·Np`，权重按转置读取 |

**失败原因逐条拆解（4 个）**：

下面每个失败点都配了两样东西：① 组件结构图（拆出来的组件怎么连）；② 源码对比（原始模型的 forward，对照 LLM 拆解产出的代码）。先说明「阶段二」是哪个环节——整个拆解分三步：**阶段一**由 LLM 提组件清单；**阶段二**由 LLM 写出每个组件的代码 + 装配分段表（每个段声明形状约束，纯形状变换段还要写变换操作）；**阶段三**由装配器把组件按分段表串起来跑数值验证。下面「源码对比」里，"原始模型的 forward"是**被拆解的目标**（不经过 LLM），"阶段二产出"才是 LLM 写出来的东西，出错都在这里。

**1. DLinear —— 拆解方案本身不可装配（并行分支）**：DLinear 的算法是「一分为二、再合二为一」——序列分解成趋势、季节两路，各自过一个线性层，最后相加。但装配分段表只支持组件排成一条首尾相接的线性链（每个组件一个输入、一个输出），无法表达「分叉再汇合」。agent 重试 5 轮，要么两路的形状对不上（形状衔接断裂），要么漏写状态声明（`consumes`），始终装配失败。

```mermaid
flowchart TD
    A["series_decomposition 组件<br/>(B,L,C)→(B,L,C)<br/>产出趋势 + 季节"] --> B["trend_linear_head 组件<br/>(B*C,L)→(B*C,H)"]
    A --> C["seasonal_linear_head 组件<br/>(B*C,L)→(B*C,H)"]
    B --> D["dual_branch_sum 组件 ✗<br/>(B*C,H)→(B*C,H)<br/>需同时吃两路输出"]
    C --> D
    style D fill:#fdecea,stroke:#d93025,stroke-width:2px
```

源码对比——上半段是**原始模型的 forward**（拆解要复刻的目标，不经 LLM）；下半段是 **LLM 在阶段二写出的组件代码** `dual_branch_sum.py`。原模型把「两路相加」写在同一个 forward 里，拆解后只能把相加拆成独立组件，靠 `self.trend_pred` / `self.seasonal_pred` 两个实例属性接收上游两路输出：

```python
# ── 原始模型的 forward（被拆解的目标）──────────────────────────
seasonal, trend = self.decompsition(x)          # 一次调用，同时产出两路 (B,L,C)
trend_out   = self.linear_trend(trend.permute(0,2,1))     # 分支 A
seasonal_out = self.linear_seasonal(seasonal.permute(0,2,1))  # 分支 B
out = trend_out + seasonal_out                  # 直接相加，两路张量就在手边

# ── 阶段二产出 · LLM 写的组件代码 dual_branch_sum.py ──────────
def forward(self, x):
    trend    = self.trend_pred        # 靠装配器预先注入的属性，❌ 不是正常数据流
    seasonal = self.seasonal_pred     # 同样靠注入
    if trend is None or seasonal is None:
        raise RuntimeError(...)       # ❌ 没注入就报错，暴露「两路输入」无处安放
    return trend + seasonal
```

问题本质：原模型的相加是「同一函数内、两个局部变量直接相加」；拆成组件后，一个组件**只有一个输入 `x`**，另一路 `seasonal` 塞不进去，只能退化成实例属性注入，于是装配器既表达不了「一次调用产出两路」，也表达不了「一个组件吃两路输入」。

**2. GRU —— 用 reshape 替代索引切片取最后时刻**：正确做法是用索引切片 `out[:, -1, :]` 取最后一步，得到 `(B*C, hidden)`；LLM 却写成 `reshape [B*C, -1]`，把 `(B*C, L, hidden)` 整个展平成 `(B*C, L*hidden)` = 3072 维，相当于把 96 个时间步全部并入特征维，而不是只取最后一步。形状检查没抓到它，是因为这条检查只核对用字母（B/L/C 这些）标注的形状，一碰到 `-1` 这种写死的数字就直接跳过、不做判定（数字维可能是 squeeze 或合并掉的部分，符号上无法分辨，为避免误伤就放过），恰好漏掉了这个偏差。

```mermaid
flowchart TD
    A["channel_independence 组件<br/>(B,L,C)→(B*C,L)"] --> B["unsqueeze_last_dim 形状变换段<br/>(B*C,L)→(B*C,L,1)"]
    B --> C["gru_encoder 组件<br/>(B*C,L,1)→(B*C,L,32)"]
    C --> D["last_timestep 形状变换段 ✗<br/>应输出 (B*C,32)<br/>实际 reshape[B*C,-1] 得到 (B*C,3072)"]
    D --> E["linear_head 组件<br/>(B*C,32)→(B*C,H) 接不上"]
    E --> F["channel_restore 组件<br/>(B*C,H)→(B,H,C)"]
    style D fill:#fdecea,stroke:#d93025,stroke-width:2px
    style E fill:#fdecea,stroke:#d93025,stroke-width:2px
```

源码对比——上半段是**原始模型的 forward**，下半段是 **LLM 在阶段二写出的装配分段表**里 `last_timestep` 这个段（纯形状变换段，只声明形状约束和变换操作，不写组件代码）。关键差异就在「取最后一步」这一行：原模型用**索引切片**，分段表里写成了 **reshape**：

```python
# ── 原始模型的 forward（被拆解的目标）──────────────────────────
out, _ = self.gru(h)            # (B*C, L, hidden)
last = out[:, -1, :]            # ✅ 索引切片：只取最后一个时间步 → (B*C, hidden)
y = self.head(last)             # (B*C, H)

# ── 阶段二产出 · LLM 写的装配分段表（last_timestep 段）─────────
# 形状约束声明 (B*C,L,32) -> (B*C,32)，但实际操作写的是：
{ "op": "reshape", "shape": ["B*C", -1] }   # ❌ 把 L×32 全展平 → (B*C, 3072)
```

切片 `out[:, -1, :]` 只保留最后一行（32 维）；`reshape [B*C, -1]` 却把 `L×32 = 96×32 = 3072` 个元素全部摊成一行。`-1` 是写死的数字，形状检查看到数字维就直接跳过，所以这一步的"应输出 32 维"和"实际 3072 维"的落差直到端到端才爆出来。

**3. Transformer —— 与 GRU 同一根因**：head 期望的输入是「最后时刻」的 `(B, d)` 向量；LLM 却用 `reshape [B, -1]` 把整个序列 `(B, L, d)` 展平成 `(B, L*d)`，导致 head 收到的向量维度从 `d` 变成 `L*d`，与权重维度不匹配，装配后前向即报矩阵相乘维度错误。

```mermaid
flowchart TD
    A["input_projection 组件<br/>(B,L,C)→(B,L,d)"] --> B["positional_encoding 组件<br/>(B,L,d)→(B,L,d)"]
    B --> C["transformer_encoder 组件<br/>(B,L,d)→(B,L,d)"]
    C --> D["last_timestep 形状变换段 ✗<br/>应输出 (B,d)<br/>实际 reshape[B,-1] 得到 (B,L*d)"]
    D --> E["prediction_head 组件<br/>(B,d)→(B,H,C) 接不上"]
    style D fill:#fdecea,stroke:#d93025,stroke-width:2px
    style E fill:#fdecea,stroke:#d93025,stroke-width:2px
```

源码对比——上半段是**原始模型的 forward**，下半段是 **LLM 在阶段二写出的装配分段表**里 `last_timestep` 段。与 GRU 同一处：原模型 head 前面是**索引切片**，分段表里写成了 **reshape**：

```python
# ── 原始模型的 forward（被拆解的目标）──────────────────────────
h = self.encoder(h)                     # (B, L, d)
y = self.head(h[:, -1, :])              # ✅ 索引切片取最后一步 → (B, d) → (B, H*C)

# ── 阶段二产出 · LLM 写的装配分段表（last_timestep 段）─────────
# 形状约束声明 (B,L,d) -> (B,d)，但实际操作写的是：
{ "op": "reshape", "shape": ["B", "-1"] }   # ❌ 全展平 → (B, L*d)
```

`head` 期望 `(B, d)`，reshape 却给出 `(B, L*d)`，维度从 `d` 变成 `L*d`，`prediction_head` 的 `nn.Linear(d, H*C)` 与输入最后一维对不上，前向直接报矩阵相乘维度错误。

**4. PatchTST —— 展平维序反了**：原模型的 head 接收 `(B*C, d, Np)`，`nn.Flatten(start_dim=-2)` 按 `d·Np` 序展平；LLM 写成了 `(B*C, Np, d)`，按 `Np·d` 序展平。两种展平结果的形状都是 `(B*C, d*Np)`（所以形状检查无法发现），但元素的排列顺序不同，线性层权重实际被按「转置」的顺序应用，端到端 maxΔ=2.47。

```mermaid
flowchart TD
    A["instance_norm 组件<br/>(B,L,C)→(B,L,C) · provides means,stdev"] --> B["channel_independence 组件<br/>(B,L,C)→(B*C,L)"]
    B --> C["patch_embedding 组件<br/>(B*C,L)→(B*C,Np,d)"]
    C --> D["transformer_encoder 组件<br/>(B*C,Np,d)→(B*C,Np,d)"]
    D --> E["encoder_output_reshape 形状变换段 ✗<br/>形状没变 (B*C,Np,d)→(B*C,Np,d)<br/>但 permute 把 d·Np 序换成 Np·d"]
    E --> F["flatten_head 组件 ✗<br/>(B*C,Np,d)→(B*C,H)<br/>按 Np·d 序展平（应 d·Np）"]
    F --> G["reverse_channel 组件<br/>(B*C,H)→(B,H,C)"]
    G --> H["denorm 组件<br/>(B,H,C)→(B,H,C) · consumes means,stdev"]
    style E fill:#fdecea,stroke:#d93025,stroke-width:2px
    style F fill:#fdecea,stroke:#d93025,stroke-width:2px
```

源码对比——上半段是**原始模型的 forward**，下半段是 **LLM 在阶段二写出的装配分段表**里 `encoder_output_reshape` 这个纯形状变换段。原模型在编码器之后先 `permute` 把维序排成 `d × Np` 再交给 head 展平，拆解后把这个 `permute` 抽成了独立段，但排出来的维序和 head 的输入约定反了：

```python
# ── 原始模型的 forward（被拆解的目标）──────────────────────────
enc_out = self.encoder(enc_out)                 # (bs, nvars, Np, d)
enc_out = enc_out.permute(0, 1, 3, 2)           # ✅ 换成 (bs, nvars, d, Np)
dec_out = self.head(enc_out)                    # FlattenHead 接收 (…, d, Np)

# FlattenHead.forward：x.flatten(start_dim=-2) 按 d·Np 序展平
# ── 阶段二产出 · LLM 写的装配分段表（encoder_output_reshape 段）──
# 该形状变换段声明的形状约束是 (B*C,Np,d) -> (B*C,Np,d)（形状没变），
# 实际操作却排了三个步骤：
{ "op": "permute", "dims": [0,2,1] },            # ❌ 第 1 步：转成 (…, Np, d)
{ "op": "reshape", "shape": ["B*C","d","Np"] },
{ "op": "permute", "dims": [0,2,1] }             # ❌ 第 3 步：又转回 (…, Np, d)
# 后面 flatten_head 组件收到的仍是 (B*C, Np, d)，按 Np·d 序展平
```

原模型展平顺序是 `d_model 在前、patch_num 在后`（`d·Np` 序）；拆解后 head 收到的是 `Np 在前、d 在后`，`nn.Linear(d*Np, H)` 的权重虽然形状相同，但每个权重元素对上的特征列顺序不同，等于权重被按「转置」的顺序读取。形状检查只看维度数量（都是 `d*Np`）看不到排列顺序，所以漏掉了。

形状检查合计 **33 过 / 0 败 / 3 跳过**；跳过的 3 个是 `denorm` / `dual_branch_sum` 这类 forward 读了外部状态槽的组件（本检查不构造状态，交由 `provides/consumes` 与 `fwm_state_declared` 检查）。

成本明细（真实 DeepSeek，前缀缓存生效）：

| 模型 | 调用 | input | output | 缓存命中 | 耗时 |
|---|---:|---:|---:|---:|---:|
| Linear | 5 | 3,968 | 659 | 512 | 3.9s |
| TCN | 13 | 10,479 | 2,082 | 3,968 | 32.0s |
| TSMixer | 13 | 11,004 | 1,960 | 4,608 | 37.0s |
| NLinear | 17 | 16,568 | 4,465 | 7,040 | 19.6s |
| GRU | 21 | 17,710 | 4,051 | 9,088 | 16.3s |
| MLP | 11 | 7,525 | 1,672 | 1,920 | 8.0s |
| Transformer | 16 | 15,340 | 2,807 | 9,212 | 21.5s |
| iTransformer | 13 | 11,602 | 3,259 | 5,120 | 13.0s |
| DLinear | 23 | 26,427 | 6,085 | 15,360 | 22.5s |
| PatchTST | 33 | 295,664 | 17,098 | 270,208 | 49.4s |
| **合计** | **165** | **416,287** | **44,138** | **327,036（78.6%）** | **223.2s** |

## 4. 失败模式分类（本轮 4 个）

| # | 失败模式 | 涉及模型 | 性质 | 形状检查能否抓 |
|---|---|---|---|---|
| 1 | 并行分支 + 相加无法用线性链表达 | DLinear | 拆解方案本身不可装配 | 组件形状全对，抓不到；卡在 11 项分段表检查 |
| 2 | 纯形状变换段用 `reshape [B,-1]` 替代索引切片取最后时刻 | GRU / Transformer | 该段写了超范围的操作；`-1` 让检查跳过 | 抓不到（组件各自形状都对） |
| 3 | 展平维序导致权重按转置读取 | PatchTST | 形状对、数值错 | 抓不到（`(B*C,Np,d)->(B*C,H)` 形状完全一致） |
| 4 | 同一 prompt 重复运行结果不一致 | 多模型 | LLM 解码的非确定性 | — |

第 2 类的来龙去脉，分三步看：

**① 有一项检查专门核对 reshape**。框架里的 `fwm_glue_shape` 检查，负责核对分段表里「纯形状变换段」写的 reshape 有没有把维度搞乱：它把段声明的输入形状，一步步推到输出形状，看对不对得上。

**② 但它定了一条保守规则：碰到 `-1` 就跳过**。只要 reshape 里出现 `-1`（或任何写死的数字，如 1 / 7），这项检查就直接跳过、不核对。原因是 `-1` 这个写法既可能表示"压缩掉大小为 1 的维度"（squeeze），也可能表示"把剩下的维度合并到一起"，光看符号无法确定它到底在做什么；而无论怎么 reshape，元素总数都不会变（由 torch 保证），所以干脆一律放过，避免误伤合法的 `-1` 用法。

**③ 代价：GRU / Transformer 的错误恰好从这里漏网**。它们拆出来的 `last_timestep` 段，声明要做的是「取最后一步」——把 `(B*C, L, 32)` 缩成 `(B*C, 32)`。但 LLM 写成了 `reshape [B*C, -1]`，实际产出的是 `(B*C, L*32)`（把 L 个时间步全并进了特征维）。因为含 `-1`，检查直接跳过，于是「声明要 32 维、实际给了 L*32 维」这个偏差没被发现，直到端到端跑起来才爆掉。

第 3 类再次印证：**静态检查 + 形状检查全过 ≠ 拆解正确**，只有端到端数值能发现权重被按转置顺序读取。

重复运行结果不一致的例子（`zoo10-gate-v2` 与 `zoo10-final` 两次独立 run 的对比存档）：GRU 从 PASS 0.0 变为 FAIL、MLP 组件数 2→3、PatchTST 从装配期崩溃变为数值 2.47。同一 prompt、同一框架下多次运行，产出并不一致，因此**单次 PASS/FAIL 只是一次解码采样的结果，不能作为该模型「可拆解」的稳定结论**。

## 5. 本轮对框架的改动

| 改动 | 作用 | 证据 |
|---|---|---|
| 新增 `framework/shape_probe.py` | 按声明输入形状造一个示例输入张量，实例化跑一遍 `forward`，比输出形状 + 有限性；识别「需要外部状态」的槽并跳过 | 离线单测：`WrongUnpack` / `WrongOut` / `TwoArgs` 三类错误全部抓到；10 模型参考组件 0 误伤 |
| 形状检查接入修复闭环 | 确定性检查失败详情一并喂回 `repair()`（原先只喂 LLM 语义评审的问题，形状检查失败等于让模型盲改） | 离线单测：v1 `(4,7)` ≠ `(4,24,7)` → 自动生成 v2，事件流记录了每一轮的失败原因 |
| 修复无进展提前退出 | 修一轮代码指纹没变就停，白烧 50KB 请求 | `component.repair_stalled` 事件 |
| 新增 `framework/runlog.py` | 每次 run 一份目录：事件流 + 每版代码 + 每次 LLM 往返 + 每轮分段表尝试 | 见 §6 |
| 新增 `zoo/compare_runs.py` | 单 run 内 v1→vN 代码演进 / 两次 run 逐模型逐组件 diff + 过程指标表 | 见 §6 |
| `fwm_state_declared`（第 11 项） | 按声明形状检查探测到组件需要外部状态时，分段表必须显式写 `consumes` | DLinear 的 `dual_branch_sum` 缺 `trend_pred/seasonal_pred` 被拦下 |
| `fwm_glue_shape` 放宽 `-1` | 含 `-1`/数字维的 reshape 跳过核对（避免误伤），但也带来了第 2 类缺口 | GRU / Transformer |
| 分段表 prompt 规则 9 / 10 | 折叠维回到输出布局要两步、状态槽必须 provides/consumes、组件段的形状约束声明逐字复制 | iTransformer 本轮 PASS |
| 两个入口都接入 | `zoo/run_llm.py` 与 `decompositions/patchtst/decompose_llm.py` 共用同一套按声明形状检查与记录器 | `patchtst-gate` run |

确定性检查项：7 → 10 → **11 项**（槽位 / 组件引用 / 纯形状变换段无组件 / 纯形状变换段只做形状变换 / 形状变换段形状推演 / 覆盖 / 段间衔接 / 首末边界 / 组件形状与提案一致 / 跨段状态闭合 / 状态声明完整性）。`--mock` 全链路 11/11 通过。

## 6. 全过程记录与代码对比（本轮新增能力）

每个 run 的目录布局（`zoo/runs/zoo10-final/`）：

```
zoo10-final/
  manifest.json              环境、模型清单、起止时间、汇总
  events.jsonl                439 条事件（追加写，崩溃也不丢前面的）
  <model>/
    proposal.json             阶段一产出（组件 + 张量形状约束 + weight_keys）
    components/<组件>/v1.py   第 1 版代码（原样，未格式化）
    components/<组件>/v1.meta.json   版本来源：attempt、触发原因、weight_map
    final/<组件>.py          本次生效的最终代码快照（36 个文件）
    fwm/attempt_1.json        分段表每次尝试的原始回复 + 本轮喂回的失败详情
    fwm/final.json            收敛后的分段表
    llm/0001.out.txt          每次 LLM 回复（prompt 默认只记哈希+长度，--save-prompts 可逐字存）
    verify.json / report.json 端到端数值结果与该模型最终记录
```

本轮实际落盘：

- `zoo10-final`：10 模型 / **62 版组件代码** / 439 事件 / 165 次 LLM 回执 / 20 次分段表尝试；
- `reports/runs/patchtst-gate`：原生实验 1 组 / **17 版代码** / 102 事件 / 38 次回执 / 2 次分段表尝试；
- 本次生效代码另存 `<run>/<model>/final/`（zoo10-final 36 个文件、patchtst-gate 7 个），可直接打开或批量 diff。**注意** `zoo/generated/<model>/` 与 `generated_components/exp/` 是覆盖式缓存，历次运行会残留旧组件文件（例如 `generated/dlinear/` 里有 7 个历史组件），代码对比请以 run 目录里的 `final/` 与 `vN.py` 为准。

对比工具已生成两份可直接查看的存档：

| 文件 | 内容 |
|---|---|
| `reports/run_zoo10_final_versions.md`（897 行） | 本轮 10 模型每个组件 v1→vN 的修复演进 + unified diff |
| `reports/run_diff_gate_vs_final.md`（680 行） | `zoo10-gate-v2` vs `zoo10-final`：过程指标对比表 + 逐组件最终代码 diff |

复现 / 常用命令：

```bash
python -m zoo.compare_runs --list
python -m zoo.compare_runs --run zoo10-final --model patchtst --versions
python -m zoo.compare_runs --a zoo10-gate-v2 --b zoo10-final --model gru
python -m zoo.compare_runs --root reports/runs --run patchtst-gate --versions
```

## 7. 局限与下一步

1. **纯形状变换段的 `-1` reshape 逃过推演**（本轮新发现）：GRU / Transformer 用 `reshape [B,-1]` 替代索引切片取最后时刻。要么允许 `select` 类纯索引算子并做实数推演，要么把「取最后时刻」的切片并入 head 组件内部（由 head 在 forward 里自己做切片，参考拆解就是这么做的）。
2. **组件级数值验证的「适配」用 reshape 掩盖了维序错误**：逐组件验证时，要把原模型内部的 4 维数据 `(B, C, d, Np)` 喂进拆解组件的 3 维输入 `(B*C, Np, d)`，中间需要一次"降维适配"。这个适配用了 `reshape`，而 reshape 只重新切块、不改变内存里元素的排列——恰好把原模型（经 `permute` 后）和拆解组件两边在内存里的元素顺序临时对齐了，于是验证时数值碰巧一致，`flatten_head` 被误报 PASS。但 reshape 掩盖不了 `nn.Linear` 权重列对应错位的真相，端到端一跑仍差 2.79。需要把这个适配从 `reshape` 改成 `permute`（显式转置），组件级数值验证才能作为维序类错误的可靠判据。
3. **分支装配**：DLinear 这类「两路预测再相加」需要分段表显式支持 fork/join；目前只能靠状态总线在线性链里模拟，agent 很难收敛。
4. **稳定性**：同一 prompt 重复运行结果不一致的问题已在 §4 记录。应跑多 seed × 多次采样取通过率，本轮 10 个模型各运行 1 次，结论只能视为一次采样的通过率。
5. **未覆盖**：Autoformer / Informer / FEDformer / TimesNet 等含分解-融合或多尺度结构的模型没纳入，拆解难度显著高于本批 10 个。

## 附：复现命令

```bash
cd D:/tscomp_decomposit

# 参考拆解：10 个模型数值等价
python -m zoo.runner

# LLM 拆解：单个 / 全部（默认自动建 run 目录；--run-id 指定名字）
python -m zoo.run_llm --models dlinear
python -m zoo.run_llm --all --workers 4 --run-id my-run
python -m zoo.run_llm --all --save-prompts      # 连 prompt 也逐字存

# 汇总表 / 代码对比
python -m zoo.make_summary
python -m zoo.compare_runs --list
python -m zoo.compare_runs --run zoo10-final --versions

# 离线自测（不调 API）
python decompose_llm.py --group exp --mock --run-id smoke
```
