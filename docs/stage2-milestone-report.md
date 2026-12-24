# Stage 1+2 中期总结：LLM 驱动的时序模型组件拆解

> 记录日期：2026-12-23
> 框架版本：v0.3（prompt_layout=cached, shape_gate=on）
> 测试模型：DLinear, NLinear, iTransformer, TSMixer, PatchTST（5 个）
> LLM：deepseek-v4-flash（openai 协议, newapi.sufe.edu.cn 代理）

---

## 一、已完成的框架改进

### 1.1 glue 算子扩展（2026-12-18）

- **改动文件**：`llm_stage2.py` + `assemble.py`
- **改动内容**：glue 操作从仅支持 `permute`/`reshape` 扩展为 20+ 种操作，包括 transpose、unsqueeze、squeeze、expand、contiguous、view、flatten、unflatten、select、indexing、repeat、chunk、split、cat、stack、add、mul 等。
- **配套能力**：
  - `_symbolic_apply_op`：对纯形状变换操作进行符号维度推演
  - `_concrete_apply_op`：用真张量执行量化验证
  - `_apply_glue`：装配器中实现所有新操作的实际执行逻辑
  - `fwm_glue_op` 检查从白名单机制改为动态推演判断

### 1.2 forward 多参数支持（2026-12-18）

- **改动文件**：`assemble.py` + `shape_probe.py`
- **改动内容**：`AssembledModel` 支持多个命名输入参数（如 `x`, `x_mark`, `dec_inp`），通过 `input_keys` 元组声明。`ShapeProbe.probe()` 新增 `forward_args` 参数支持多参数前向探测。
- **向后兼容**：`input_keys=("x",)` 时保持原有单参数行为。

### 1.3 权重对齐放宽（2026-12-18）

- **改动文件**：`artifacts.py` + `llm_stage2.py` + prompt 模板
- **改动内容**：
  - `weight_map` 从"必须"改为"可选"（仅 `use_weight_structure=True` 时强制）
  - 新增 `align_weight_keys()` 函数：精确匹配 → 去公共前缀 → 后缀匹配三级降级
  - prompt 中相应调整 weight_map 的要求描述

### 1.4 Prompt 质量改进（2026-12-18）

- **改动文件**：`llm_stage1.py`（`_propose_system` / `_propose_user`）、`contracts.py`、`slots.py`
- **改动内容**：
  - 明确 contract 边界："组件自身 forward 的实际输入输出形状"
  - JSON schema 中澄清 contract 与 glue 的语义区别
  - 新增 `check_contract_continuity()`：相邻组件形状衔接检查
  - 槽位 contract 更新为"参考形状"而非组件精确形状

### 1.5 F1 修复：fwm_component_contract 检查过严（2026-12-21）

- **改动文件**：`llm_stage2.py`（删除 ~Line 891-919 的 `fwm_component_contract` 检查）
- **问题**：将提案阶段的 contract 与分段表逐字比对，没有考虑 glue 段插入后 contract 自然变化的情况，对 DLinear 的 `series_decomp` 产生了假阳性拒绝。
- **修复方式**：删除该检查，保留更底层的形状衔接连续性和状态闭合检查。

---

## 二、测试结果总览

| 模型 | 状态 | 终止阶段 | 用时 | 形状门 | 错误摘要 |
|------|------|---------|------|--------|---------|
| TSMixer | ✅ PASS | verify (done) | 195.8s | 3/0/0 | - |
| DLinear | ❌ FAIL | forward_mappings | 168.5s | 2/2/0 | glue cat 量化和符号推演失败 |
| NLinear | ❌ FAIL | verify (assemble) | 413.2s | 2/1/0 | detrend declares provides=["seq_last"] but instance has no .seq_last |
| iTransformer | ❌ FAIL | forward_mappings | 183.5s | 3/0/0 | glue channel_fold reshape 量化推演失败；decoder repair dead-loop |
| PatchTST | ❌ FAIL | verify (assemble) | 276.6s | 4/1/0 | InstanceNorm declares provides=["means","stdev"] but instance has no .means |

### 2.1 TSMixer — 完全通过

**组件分解**：`time_mixing_mlp` → `feature_mixing_mlp` → `output_head`

TSMixer 结构简单（两个时间/特征维度 MLP 加一个线性输出头），LLM 一次完成提案和实现，无需 refine 轮次。数值验证 max|Δ|=0.0，权重加载完全对齐。

---

## 三、遗留问题（按优先级排序）

### P0 — F2: glue 形状推演失败（影响 2/5 模型）

**影响模型**：DLinear（cat 操作）、iTransformer（channel_fold reshape 操作）

**错误详情**：
- DLinear：`concat_trend_seasonal` 的 `cat` 操作需要量化推演但降级失败
- iTransformer：`channel_fold` 的 reshape 操作符号推演时计算目标形状错误：`shape '[28, 1, 32]' is invalid for input of size 672`

**根本原因**：
1. `_symbolic_apply_op` 对 `cat`/`reshape` 等操作的符号推演未正确处理 `B*C` 合并维度的情形
2. `_concrete_apply_op` 的降级路径在遇到形状不匹配时直接抛异常而非给出建议

**修复方向**：
- 符号层：对 `cat` 增加维度兼容性检查，对 `reshape` 验证目标元素数与源元素数一致
- 量化层：降级失败时附加诊断信息（期望元素数 vs 实际元素数）
- 考虑对 `cat` 这种需要多输入的 glue 操作采用更保守的推演策略

### P0 — F3: provide/consume 声明与实际组件接口不匹配（影响 3/5 模型）

**影响模型**：NLinear（seq_last）、PatchTST（means, stdev）、iTransformer（decoder C hidden in B*C）

**错误详情**：
- NLinear：`detrend` 的 fwm 声明 `provides=["seq_last"]`，但组件实例没有 `.seq_last` 属性
- PatchTST：`InstanceNorm` 声明 `provides=["means", "stdev"]`，实例没有 `.means`
- iTransformer：decoder 组件需要知道通道数 C 来 reshape `(B*C, H)` → `(B, H, C)`，但 contract 格式 `(B*C, 1, d_model)` → `(B, H, C)` 把 C 隐藏在 B*C 中，LLM 在 repair 循环中无法自行推断

**根本原因**：
流水线中 fwm 生成和组件代码生成是独立的两步。LLM 在 fwm 阶段声明了某个组件的额外产出（provides），但没有在组件代码生成阶段相应地修改组件来暴露这些产出。装配器的 `_check_forward_mappings` 会严格校验 provides 是否存在于实例的 forward 返回值中。

**修复方向**：
- fwm 生成后增加一个"组件接口校验"步骤：对每个声明了 provides 的组件，验证其 forward 返回值或属性确实包含这些键
- LLM prompt 中增加约束：声明 provides 时必须同时修改组件的 forward 返回格式
- 或者采用更宽松的策略：装配器通过返回值解包自动发现可用的状态，而非依赖 LLM 显式声明

### P1 — F4: 形状门拒绝合法组件（影响 1/5 模型）

**影响模型**：PatchTST（PatchEmbedding）

**错误详情**：
PatchEmbedding 声明输出 `(28, 12, 32)`，形状门前向实际输出 `(28, 6, 32)`。config 中 `patch_len=16, stride=8`，理论 `Np = (96-16)/8 + 2 = 12`，但实际实现中的额外截断逻辑导致 Np=6。

**根本原因**：
阶段一提案阶段计算 contract 形状时使用了简化的数学公式，没有精确对齐具体模型的实现细节（PatchTST 中的 padding/clip 逻辑）。

**修复方向**：
- 提案阶段使用 `ShapeProbe` 对关键组件进行预探测，而非纯数学推导
- 或者在形状门失败时自动修正 contract 并重试，而非直接拒绝

### P2 — 线性链拓扑假设

**影响范围**：整体架构限制

**描述**：`pipeline.py` 的装配器目前仅支持 `A → B → C → D` 的线性链拓扑，不支持多流并行（如 Transformer 的残差连接 + 主路径）或多分支结构。

**影响**：当前测试的 5 个模型均为线性链结构（或可通过 glue 模拟并行），但扩展到更复杂的模型（如 InceptionTime、TCN 残差块）时会遇到架构性瓶颈。

---

## 四、模型适配分析

| 模型 | 结构复杂度 | 源码量 | 拆解难度 | 当前瓶颈 |
|------|-----------|--------|---------|---------|
| TSMixer | 低（纯 MLP） | 小 | 低 | -（已通过） |
| NLinear | 低（单 Linear + norm） | 小 | 低→中 | F3: provide/consume |
| DLinear | 中（decomp + 2 Linear） | 小 | 中 | F2: glue cat |
| PatchTST | 高（Transformer + patch） | 大（4 files） | 高 | F3 + F4 |
| iTransformer | 高（Transformer + variable） | 大 | 高 | F2 + F3 |

**观察**：模型结构越复杂、源码量越大，LLM 的拆解质量越不稳定，且更容易触发框架层面的校验边界问题。TSMixer 作为最简单的模型，一次通过。

---

## 五、后续工作

1. **修复 P0 问题**：
   - F2: 修复 glue 符号/量化推演中 cat 和 reshape 的 bug
   - F3: 增加 provides/consumes 校验与组件接口的联动检查
2. **修复 P1 问题**：
   - F4: 改进形状门失败时的自动修正机制
3. **重新测试**：修复后对所有 5 个模型重新跑 stage1 + stage2
4. **推进 stage3**：在 stage2 稳定通过后，启动权重加载和数值校验的完整流水线
5. **扩展模型池**：修复完成后引入更多模型测试，特别是多分支结构的模型以突破线性链假设