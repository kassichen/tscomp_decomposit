# Limeiqi 拆解框架对比分析

> 分析日期：2026-12-23
> 路径：`D:/tscomp_decomposit/limeiqi/component_equivalence/`

---

## 一、整体架构对比

| 维度 | Limeiqi 框架 | 我们的框架 (TSCOMP) |
|------|-------------|-------------------|
| 阶段数量 | 4 阶段（explore → planner → decomposer → verify） | 3 阶段（propose → implement → verify） |
| 阶段一 | explore：LLM 分析源码机制，输出机制清单 + forward 串讲 | propose：LLM 直接按槽位输出组件提案 + contract |
| 阶段二 | planner：LLM 规划组件边界，输出 5 固定槽位分配 + 装配顺序 | implement：LLM 生成组件代码，框架自动校验 + repair 循环 |
| 阶段三 | decomposer：LLM 生成组件代码 + weight_mapping + forward_mappings | forward_mappings：框架从 proposal 推导 + LLM 补充修正 |
| 验证方式 | 手写 per-model verifier（两层：逐槽位 hook + 整模回装） | 通用形状门 + 自动装配 + 数值验证 |
| 槽位方案 | 固定 5 槽位：preprocessing / embedding_tokenization / encoder / decoder / postprocessing | 动态槽位（当前 5 个：input_transform / embedding / encoder / decoder / output_transform） |

---

## 二、核心差异分析

### 2.1 拆分策略：固定槽位 vs LLM 自主提案

**Limeiqi（固定 5 槽位）**：
- 所有模型强制拆成 preprocessing / embedding / encoder / decoder / postprocessing
- no_op 组件用于不需要的槽位（如 DLinear 的 encoder 是不存在的，用恒等映射）
- 优点是结构一致，验证可复用；缺点是某些模型的自然划分可能和槽位边界冲突

**我们的框架（LLM 自主提案+槽位引导）**：
- 框架提供 5 个参考槽位但不强制，LLM 可自主确定组件边界
- 更灵活，但也更容易产生 contract 不匹配问题

### 2.2 代码生成方式

**Limeiqi**：
- 三步纯 LLM 流水线（explore → planner → decomposer），每步调一次 LLM
- decomposer 一次输出所有组件代码
- **无 repair 循环**，LLM 出错就是出错，验证阶段发现

**我们的框架**：
- 一点生成 + 语义评审 + repair 循环
- 每个组件独立评审，不通过的返回 LLM 修复
- 缺点是 LLM 可能在 repair 循环中 diverged（如 iTransformer decoder）
- 优点是理论上可以通过迭代提高质量

### 2.3 验证策略对比

**Limeiqi（两层验证，per-model verifier）**：
- 第 1 层（L1）：在原生模型上挂 forward hook 抓中间张量，每个槽位组件的输出与原生对应位置比对
- 第 2 层（L2）：5 个槽位组件串联，整模输出与原生模型比对
- **每个模型手写 verifier**（`verify_dlinear`, `verify_patchtst`, ...），指定哪些 hook 对应哪些组件
- 权重迁移用 `smart_transfer_weights`：声明 mapping + suffix/normalized fallback

**我们的框架（通用自动验证）**：
- 形状门：自动探测组件 forward 输入输出形状，与 contract 比对
- 自动装配：根据 forward_mappings 自动串联组件（线性链）
- 统一数值验证：随机输入上的 allclose 检查
- 优点是通用，无需每个模型手写；缺点是线性链假设限制了复杂拓扑

### 2.4 权重迁移

**Limeiqi**：`transfer_weights_smart` 函数实现了三级降级匹配（精确前缀匹配 → 后缀匹配 → 归一化键名匹配），每模型 hand-crafted remaps（如 `"layers." → "attn_layers."`）

**我们的框架**：`align_weight_keys` 函数实现了三级降级（精确匹配 → 去公共前缀 → 后缀匹配），prompt 让 LLM 主动生成 weight_map

### 2.5 测试结果对比

| 指标 | Limeiqi（10 模型） | 我们的框架（5 模型） |
|------|-------------------|-------------------|
| 完全通过 | 5/10：DLinear, TimesNet, TimeMixer, Informer, FEDformer | 1/5：TSMixer |
| 部分通过 | 3/10：PatchTST(4/5), iTransformer(4/5), Nonstationary(4/5) | 0/5 |
| 失败 | 2/10：Autoformer(2/5), Crossformer(2/5) | 4/5 |
| 验证方式 | 两层验证（逐槽位 + 整模） | 形状门 + 自动装配 + 数值验证 |

**关键发现**：Limeiqi 的 10 模型中 5 个完全通过（L1=5/5, L2 allclose=True），但它的验证方式是**手写 per-model verifier**，每个模型单独编码钩子位置和组件实例化逻辑，相当于人工介入了验证过程。

---

## 三、对我们的启发

### 3.1 可借鉴的设计

1. **explore → planner → decomposer 三步流水线**：相比我们的一步提案，增加一个 explore 步骤让 LLM 先理解源码机制再规划组件边界，可能减少 contract 错误。特别是对 PatchTST 这样结构复杂的模型，先让 LLM 串讲 forward 流程再拆解更可靠。

2. **固定槽位 + no_op**：强制 5 槽位覆盖 + 允许 no_op，简化了验证逻辑。我们的动态槽位虽然灵活但增加了跨模型对比的复杂度。

3. **两层验证策略**：L1 逐槽位 hook 比对可以精确定位哪个组件出错（我们的形状门也可以做到，但缺少与原生中间张量的直接比对）；L2 整模回装检验最终对齐。

4. **手写 verifier 的思路**：虽然不适合通用框架，但在调试阶段对每个模型手写一个 verifier 可以快速定位问题组件，这值得我们在后续调试中采用。

### 3.2 需要继续坚持的方向

1. **通用自动验证**：我们的形状门 + 自动装配在理念上更优——不需要每个模型手写 verifier，靠 contract 和形状推演自动发现错误。问题在于实现还不够健壮（F2: glue 推演 bug, F3: provide/consume 不一致）。

2. **repair 循环**：虽然 iTransformer 出现了 dead-loop，但修复 ask 的质量和 repair 的收敛条件是框架改进的方向，放弃 repair 回到"一次生成"不可取。

3. **动态槽位**：固定槽位虽然简单，但对 Autoformer（有季节性分解 + trend 双路径）和 Crossformer（多尺度）这样的复杂模型不够灵活，这些模型在 limeiqi 框架中也是失败的。

### 3.3 可复用的技术细节

1. **`transfer_weights_smart`** 的三级降级算法比我们的 `align_weight_keys` 更成熟，特别是 slot-scoped disambiguation（当 enc/dec 共享同类时用槽位名消歧）。可以考虑移植到 `artifacts.py`。

2. **L1 逐槽位验证的 hook 策略**：对每个组件在原生模型上 hook 对应层，然后用组件输出和原生中间做比较。我们可以把形状门的"前向探测"改成"与原生中间张量比对"，诊断能力更强。

3. **Config 参数 alias map**：`instantiate_component` 中的 alias 映射（`c_in` → `enc_in`, `patch_num` → `(seq_len - patch_len) // stride + 2` 等）对组件实例化很有用，可以减少 "组件实例化失败" 的错误。

---

## 四、建议的融合路径

1. **短期**：修复 F2（glue 推演）和 F3（provide/consume 校验）后，引入 limeiqi 的 L1 逐槽位验证作为可选调试模式
2. **中期**：参考 explore → planner → decomposer 三步结构，优化 stage1 的 LLM prompt 流程
3. **长期**：借鉴 `transfer_weights_smart` 的算法，改进 stage3 的权重迁移