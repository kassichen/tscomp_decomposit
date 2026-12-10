# PatchTST 拆解报告（TSCOMP 三阶段流水线）

> 目标：验证按论文槽位 schema 拆解出的组件在重组后是否与原模型等价（RQ1/RQ2 客观数值判据）。
> 源模型：`source_model/models/PatchTST.py`（long_term_forecast，ETTh1 配置）

## 1. 三阶段流水线结果

| 阶段 | 论文对应 | 结果 |
|---|---|---|
| Decomposition Proposal | Eq. 3（Agentexp/Agentplan/评审迭代） | 4 个机制组件 + 3 段 glue |
| Component Implementation | Eq. 4（Agentimp + 确定性检查） | 4/4 检查全过 |
| Global Consolidation | Eq. 5（ExecCheck + 失败签名） | 0 失败签名，全部 verified |

## 2. 组件清单（component_manifest）

| 组件 | 槽位 | role | 参数 | 权重映射 | 确定性检查 |
|---|---|---|---|---|---|
| Normalization | normalization | implement-new | 0 | 无（无参数） | 6/6 |
| Tokenization | embedding | implement-new | 2048 | patch_embedding.->tokenization. | 6/6 |
| Backbone | backbone | implement-new | 265216 | encoder.->backbone.encoder. | 6/6 |
| OutputHead | output_head | implement-new | 147552 | head.->output_head. | 6/6 |

## 3. Forward 段 → 组件映射（forward_mappings）

| order | forward 段 | 槽位 | 组件 | 张量形状约束 | 源码 |
|---|---|---|---|---|---|
| 0 | norm | normalization | Normalization | (B,L,C)->(B,L,C) | models/PatchTST.py:forecast L83-88 |
| 1 | permute | glue | glue | (B,L,C)->(B,C,L) | models/PatchTST.py:forecast L91 |
| 2 | patching + input encoding | embedding | Tokenization | (B,C,L)->(B*C,Np,d) | models/PatchTST.py:forecast L93 + layers/Embed.py:PatchEmbedding |
| 3 | encoder | backbone | Backbone | (B*C,Np,d)->(B*C,Np,d) | models/PatchTST.py:forecast L97 + layers/Transformer_EncDec.py:Encoder |
| 4 | reshape + permute | glue | glue | (B*C,Np,d)->(B,C,d,Np) | models/PatchTST.py:forecast L99-102 (channel-independent 重排) |
| 5 | flatten head | output_head | OutputHead | (B,C,d,Np)->(B,C,H) | models/PatchTST.py:forecast L105 + FlattenHead |
| 6 | permute | glue | glue | (B,C,H)->(B,H,C) | models/PatchTST.py:forecast L106 |
| 7 | denorm | reverse_norm | Normalization | (B,H,C)->(B,H,C) | models/PatchTST.py:forecast L109-112 |

## 4. 数值等价验证（forward 等价在 eval 模式；梯度在 train 模式同 RNG 状态）

### 4.1 端到端重组等价（RQ2，Step 1）

- 判据：`torch.allclose(atol=1e-5, rtol=1e-4)` → **通过**
- max|Δ| = 0.000e+00
- 最大相对误差 = 0.000e+00

### 4.2 组件级 golden 漂移表（RQ1，Step 2）

| 组件 | max\|Δ\| | allclose |
|---|---|---|
| Normalization.norm | 0.000e+00 | ✔ |
| Tokenization | 0.000e+00 | ✔ |
| Backbone | 0.000e+00 | ✔ |
| OutputHead | 0.000e+00 | ✔ |
| Normalization.denorm | 0.000e+00 | ✔ |

### 4.3 梯度一致性（Step 4，train 模式，同 RNG 状态）

- 同权重 / 同输入 / 同 MSE loss，参数梯度 `allclose(1e-5/1e-4)` → **通过**（37/37 参数）
- loss 差 = 0.000e+00，max|Δgrad| = 0.000e+00
- 结论：拆解不仅 forward 一致，**学习动态（优化轨迹）也一致**

## 5. 客观化 Consistency 分（对齐论文 0–4）

- 判据：端到端 + 组件级 `allclose(1e-5/1e-4)` 全过 → **4 = 机制完整保留**
- 加测（论文没有）：梯度一致性 37/37 参数一致，拆解未改变训练语义。

## 6. 说明

- Channel-Independent 机制在本实现中由 glue（permute + reshape 成 B*C）结构性达成，无学习参数，按粒度规则不拆成组件。
- Normalization 在原模型中是内联代码（无 affine RevIN），拆为 implement-new 无参数组件，与源码逐行对齐。
- 所有组件保留与原模型一致的子结构命名，权重经前缀映射直灌（论文 §5.1 建议做法）。
