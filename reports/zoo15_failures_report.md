# 4 个失败模型重新拆解报告（zoo15-failures vs zoo10-final）

> 重新运行时间：2026-12-15，API: sufe 代理 `deepseek-v4-flash`
> 对比基准：`zoo10-final`（6 PASS / 4 FAIL），DeepSeek 官方 API `deepseek-chat`

## 总览

| 模型 | zoo10-final（官方 API） | zoo15-failures（sufe 代理） | 变化 |
|---|---|---|---|
| DLinear | FAIL — 分支无法线性链表达 | FAIL — 同上，新增 glue 检查拦截 | ❌ 根因未变 |
| GRU | FAIL — reshape `[B,-1]` 替代切片 | FAIL — 形状门拦截（squeeze 被 ban） | ❌ 根因未变，提前暴露 |
| Transformer | FAIL — reshape `[B,-1]` 替代切片 | FAIL — 提案写错契约 | ❌ 更严重了 |
| **PatchTST** | FAIL — maxΔ=2.47，展平维序错 | FAIL — **所有组件实例化失败** | ❌ 大幅回退 |

以下逐条拆解本轮 4 个失败。

---

## 1. DLinear —— 本轮 FAIL（与上轮同根因）

| 维度 | 内容 |
|---|---|
| 走到哪一步 | forward_mappings（11 项确定性检查） |
| 上轮根因 | 并行两路 + 相加无法用线性链表达 |
| 本轮根因 | **完全一致**，但新增检查多抓出几个问题 |

### 本轮唯一变化

`zoo10-final` 阶段二**没有**形状检查的那几项——`fwm_glue_op` 拦截了 glue 段的非法 provides/consumes、`fwm_glue_shape` 拦截了形状推演错误等。这些问题上轮就已经存在（但上轮没这些检查就放过了）：

```
错误详情：
1. 形状衔接断裂：glue_reshape_trend_back((B,H,C)) -> glue_reshape_seasonal((B,L,C))
    —— 趋势股的输出 (B,H,C) 接不上季节段的输入 (B,L,C)
2. 组件形状与提案不一致：residual_add 分段表写 (B,H,C)->(B,H,C) ≠ 提案写 (B,L,C)->(B,L,C)
3. 跨段状态不闭合：4 个 glue 段不应声明 provides/consumes
```

**结论**：DLinear 的"一分为二再相加"本质上是分支拓扑，线性链框架无法表达。这不是 API 或模型能力能解决的问题，需要框架支持 fork/join。

---

## 2. GRU —— 本轮 FAIL（同类根因，提前暴露）

| 维度 | 内容 |
|---|---|
| 走到哪一步 | forward_mappings（11 项确定性检查） |
| 上轮根因 | `last_timestep` glue 段用 `reshape [B*C,-1]` 替代索引切片，展平成 3072 维 |
| 本轮根因 | **新出现的语义评审问题导致提案和分段表不一致**，且 `squeeze` 被 shape gate 拦截 |

### 本轮关键差异

本轮 GRU 拆出了**4 个组件**（与上轮不同）：
- `channel_adaptation` (B,L,C)->(B*C,L)
- `gru_encoder` (B*C,L,1)->(B*C,1,32)  ← **注意输入变成了 (B*C,L,1)，多了一个 squeeze 维度**
- `linear_head` (B*C,32)->(B*C,24)
- `reverse_adaptation` (B*C,24)->(B,24,C)

错误详情：
```
1. glue 只允许 permute/reshape（其余算子必须由组件实现）: ['squeeze_last_dim: squeeze']
2. 组件未被映射: ['reverse_adaptation']
3. 装配链输出是 (B,24,C)，必须是 (B,H,C)
4. 组件形状与提案不一致：
   - channel_adaptation: 分段表写 (B*C,L,1)->(B*C,1,32) ≠ 提案写 (B,L,C)->(B*C,L)
   - gru_encoder: 分段表写 (B*C,1,32)->(B*C,1,32) ≠ 提案写 (B*C,L,1)->(B*C,1,32)
```

**核心问题**
1. LLM 这次没有把「通道折叠」全放在组件里，而是拆出了一个 glue `squeeze_last_dim`（用 squeeze 算子，但框架只允许 glue 用 permute/reshape）——从 `(B*C,L,1)` 挤成 `(B*C,1,32)` 有问题
2. `reverse_adaptation` （反折叠）没有被装配分段表引用
3. 提案契约和分段表契约不一致（`channel_adaptation` 和 `gru_encoder` 两端各执一词）

**结论**：GRU 的失败本质跟上轮一样——「通道折叠 → 编码 → 取最后 → 线性头 → 反折叠」这个流程里有多个单步组件容易产生契约错位。本轮更差（走到 forward_mappings 阶段就卡住了），因为 LLM 对 GRU 做了不同的拆解方案（多了一个 squeeze 步骤）。

---

## 3. Transformer —— 本轮 FAIL（根因变化）

| 维度 | 内容 |
|---|---|
| 走到哪一步 | forward_mappings（11 项确定性检查） |
| 上轮根因 | `last_timestep` glue 段用 `reshape [B,-1]` 替代索引切片 |
| 本轮根因 | **阶段一提案就写错了**：`input_projection` 契约被写成 `(B,L,C)->(B*C,Np,d)`（这是 PatchTST 的契约！） |

### 本轮关键差异

```
错误详情：
1. glue 的 op 推不出声明的形状：
   "glue_reshape_to_BxC_L_d: reshape ['B*C','L','d'] 不能由 (B,L,d) 连续合并/拆分"
   —— 因为阶段一 smeared 了 C ⟂ L，reshape 没法定向拆成 (B*C,L,d)
2. 组件形状与提案不一致：
   input_projection: 分段表写 (B,L,C)->(B,L,d) ≠ 提案写 (B,L,C)->(B*C,Np,d)
   —— **提案阶段就把契约写错了**，(B*C,Np,d) 是 PatchTST 的契约
```

**这是本轮最严重的新问题**：阶段一 LLM 把 Transformer 的 `input_projection` 契约写成了 `(B,L,C)->(B*C,Np,d)`，这明显是混淆了 Transformer 和 PatchTST 的张量形状约束。`(B*C,Np,d)` 是 PatchTST 经过 patch_embedding 后的形状，不是 Transformer 的。结果导致 stage2 装配分段表无法对齐。

上轮 Transformer 是「走到了验证阶段但端到端 FAIL（reshape 冒充切片）」——至少拆对了，只是 glue 写错。本轮连阶段一的组件清单就出错了。

**结论**：这是 LLM 的"幻觉"问题——把不同模型的契约混在一起。新 API 的 `deepseek-v4-flash` 在浅层模型（Linear/MLP 等）上没问题，但在 Transformer 这类较复杂模型上，阶段一契约生成出现了混淆。

---

## 4. PatchTST —— 本轮 FAIL（大幅回退）

| 维度 | 内容 |
|---|---|
| 走到哪一步 | instantiate（组件实例化阶段） |
| 上轮根因 | maxΔ=2.47，flatten_head 展平维序 Np·d vs d·Np |
| 本轮根因 | **7 个组件全部实例化失败**: `'NoneType' object is not callable` |

```
错误详情：7 个组件全部实例化失败
Instance Normalization: 'NoneType' object is not callable
Channel Independence: 'NoneType' object is not callable
Patch Embedding: 'NoneType' object is not callable
Transformer Encoder: 'NoneType' object is not callable
FlattenHead:  实例化失败（无 FlattenHead 错误信息）
Reverse Channel Independence: 'NoneType' object is not callable
De-Normalization: 'NoneType' object is not callable
```

`'NoneType' object is not callable` 这个错误意味着 LLM 在阶段二生成的组件代码中，构造函数 `__init__` 里有某个 `nn.Module` 未正确导入或初始化（典型例子：`self.fc = None` 然后在 forward 里 `self.fc(x)`）。说明 LLM 为 PatchTST 生成的组件代码在语法/结构上有系统性缺陷。

上轮虽然也失败，但至少走到了「端到端验证」阶段（maxΔ=2.47，形状检查全过）。本轮连静态实例化都没通过。

**结论**：本轮 PatchTST 在组件代码质量上大幅回退，推测新 API 的 `deepseek-v4-flash` 模型在生成复杂组件代码（7 个组件相互依赖）时稳定性不如之前的 `deepseek-chat`。

---

## 总体对比

| 维度 | zoo10-final（DeepSeek 官方） | zoo15-failures（sufe 代理） |
|---|---|---|
| API | `https://api.deepseek.com/v1` | `https://newapi.sufe.edu.cn/v1` |
| 模型 | `deepseek-chat` | `deepseek-v4-flash` |
| 成功模型 | 6/10（LR MLP NLinear TCN iT TSMixer） | 未跑这 6 个（无新增失败信息） |
| 失败模型 | DLinear GRU Transformer PatchTST | DLinear GRU Transformer PatchTST |
| 失败阶段变化 | 全部走到 verify | DLinear → fwm（同级别），GRU → fwm（回退），Transformer → fwm（回退），PatchTST → instantiate（大幅回退） |

### 问题归类

**A. 框架级缺陷（2/4）——换 API 也无法修**

1. **DLinear 并行分支**：链路网络不支持 fork/join 拓扑。线性链顺序【分解→趋势线性→季节线性→相加】，本质是 DAG，不是线性链。需要框架增加分支/合并的声明支持。
   - 上轮：forward_mappings 挂
   - 本轮：forward_mappings 挂

2. **GRU / Transformer 的「取最后时刻」模式**：用 `nn.GRU`/`nn.TransformerEncoder` 后跟索引切片取最后一步，这个切片操作在拆解后有两种处理方式：
   - 方式 A（上轮）：做成 pure shape glue（reshape -1 错误）
   - 方式 B（本轮）：做成 squeeze 被 glue_op check 拦截
   两种方式都有问题。正确做法是把切片并入 head 组件内部（参考拆解就是这么做的）。

**B. LLM 稳定性问题（2/4）——新 API 稳定性更差**

3. **Transformer 阶段一契约混淆**（本轮新增 worse）：阶段一把 `input_projection` 的契约写成了 `(B,L,C)->(B*C,Np,d)`，这是 PatchTST 的契约。
4. **PatchTST 组件代码系统性缺陷**（本轮大幅回退）：7 个组件全部 `NoneType` 实例化失败，上轮至少跑到端到端验证。

### 总结

**DLinear 和 GRU/Transformer 属于框架可预见的限制**，不是 API 换不换的问题。**Transformer 本轮和 PatchTST 的状况变化**提示 `deepseek-v4-flash` 在复杂模型拆解场景下的稳定性不如 `deepseek-chat`，阶段一的契约生成和阶段二的组件代码质量都明显变差。