# TSCOMP-Agent 框架阶段性工作汇报（2026-12-18）

## 项目概述

基于 TSCOMP-Agent 方法论的时序模型自动拆解框架，通过三阶段流水线将复杂时序预测模型的结构化 forward 计算图自主拆解为可独立验证的语义组件群：

1. **阶段一（Decomposition Proposal）** —— LLM 读取模型源码，识别独立计算机制，输出组件划分方案与张量形状约束（tensor shape contracts）
2. **阶段二（Component Implementation）** —— LLM 为每个组件生成可实例化的 PyTorch 模块代码 + 装配分段表（forward mappings），经确定性检查验证（语法、导入、注册、前向形状一致性）
3. **阶段三（Reassembly & Numerical Verification）** —— 装配器按分段表组装组件、灌入原模型权重，以 `torch.allclose(atol=1e-5, rtol=1e-4)` 判定数值等价性

### 五阶段槽位定义

阶段一输出的分解方案受限于一组固定的标准化接口（即槽位），每个槽位对应 CombinationTS 论文中的一个正交阶段：

| 槽位 | 参考形状 | 功能描述 |
|------|---------|---------|
| `input_transform` | `(B,L,C)->(B,L,C)` | 输入变换：注入结构先验（RevIN 归一化、季节分解、去趋势等），形状不变 |
| `embedding` | `(B,L,C)->(B*C,Np,d)` | 视图嵌入：决定 tokenization 策略（patch/variate/point-wise），将输入投影到隐空间 |
| `encoder` | `(B*C,Np,d)->(B*C,Np,d)` | 编码器：在隐张量上做 token 间交互（Attention/MLP/Identity），形状不变 |
| `decoder` | `(B*C,Np,d)->(B,H,C)` | 解码器：将处理后的隐特征投影到预测长度，展开折叠的通道维 |
| `output_transform` | `(B,H,C)->(B,H,C)` | 输出变换：输入变换的逆操作（逆归一化、加回趋势等），形状不变 |

组件划分的粒度约束包括：每个组件对应一个独立计算机制；不将纯形状变换（reshape/permute）独立为组件；不跨槽位打包多个机制。

---

## 测试模型

实验选取了 5 个来自长程时间序列预测领域的代表性模型，涵盖三类计算范式：

| 类别 | 模型 | 核心计算机制 |
|------|------|-------------|
| 线性 | DLinear, NLinear | 趋势-季节分解后双线性、去基线后线性 |
| MLP | TSMixer | 时间混合-通道混合交替 |
| Transformer | iTransformer, PatchTST | 反转注意力（变量作 token）、patch 分词 |

统一实验配置：seq_len=96, pred_len=24, enc_in=7, d_model=32。

---

## Prompt 修复：阶段一三处系统性缺陷

基于上述 5 个模型的阶段一回归测试识别并修复。

**问题 A — contract-glue 边界混淆（4/5 模型）**
LLM 在 glue 列表中用自然语言描述形状变换，而 `check_contract_continuity` 仅解析 contract 字段的维度标签。两者语义脱节导致 refine 无法收敛。

修复：system prompt 要求 glue 使用精确形状格式 `(dims)->(dims)`，JSON schema 示例中去除文字说明。

**问题 B — refine 反馈不精确（3/5 模型）**
检查的 concern 仅输出"缺少 glue 段"，未引用 LLM 已有的 glue 条目。LLM 看到自己的 glue 列表已有描述文字（虽非精确格式），认为 refine 已完成，3 轮迭代后零变化。

修复：concern 引用现有 glue 条目并明确要求精确格式；新增冗余检测，避免反复报告同一 gap。

**问题 C — 源码 forward 顺序错位（PatchTST）**
LLM 以领域知识（"归一化应为 (B,C,L) 布局"）覆盖源码实际执行顺序（norm 在 permute 前，吃 (B,L,C)）。

修复：system prompt 强调"glue 数组顺序即 forward 执行顺序"，禁用文字描述位置。

### 阶段二框架三处结构性问题

**1. glue 算子扩展（2 → 23 种操作）**

问题：原框架仅允许 permute 和 reshape 作为纯形状变换段的操作，而实际模型包含大量无参数张量操作（transpose、unsqueeze、squeeze、flatten、unflatten、cat、chunk、add、indexing 等），均被非法判拒。

修改：装配器的 glue 执行引擎扩展至 23 种 op；新增符号推演（维度标签层面）和量化推演（构造虚拟张量真实执行 op）两套形状验证机制；确定性检查白名单同步扩展。

**2. forward 多参数硬编码特判**

问题：装配器 `AssembledModel.forward` 写死"仅首个组件可接收多参数"，但实务中非首段组件（如 embedding）同样可能接收 `x_mark` 等多参数输入。

修改：`ForwardMapping` 新增 `inputs: list[str]` 字段，由 LLM 显式声明参数来源（output/x/state.X）。装配器据此统一构造参数，移除位置特判。

**3. 权重对齐路径放宽**

问题：原框架要求 LLM 对每个参数键显式写 `weight_map`。LLM 对复杂嵌套结构（如 Transformer 多层 attention）极易写错或遗漏。

修改：`weight_map` 改为可选。新增 `align_weight_keys()` 实现三级降级匹配：精确匹配 → 去公共前缀 → 后缀匹配。将权重对齐从 LLM 生成转移至确定性算法。

### 前向形状一致性检查（形状门）

新增 `framework/shape_probe.py`：按组件声明的输入形状构造虚拟张量，实例化后实际执行 forward，验证输出形状一致性与数值有限性。该检查已接入修复闭环——失败详情（含 RuntimeError）自动喂回 LLM 的 repair 循环。

---

## 阶段一修复验证结果

修复 prompt 后，对新框架下 5 个模型执行阶段一拆解：

| 模型 | 组件 | glue | refine 轮 | 状态 |
|------|------|------|-----------|------|
| PatchTST | 6 | 5 | 1 | 通过 |
| DLinear | 4 | 4 | 0 | 通过 |
| iTransformer | 4 | 3 | 0 | 通过 |
| TSMixer | 3 | 3 | 0 | 通过 |
| NLinear | 3 | 2 | 0 | 通过 |

修复前 3/5 模型需 3 轮 refine 且不收敛，修复后 5/5 在 0-1 轮内通过。LLM 总调用 11 次，input tokens 26.4K。

---

## 阶段二测试结果（新框架，2026-12-18）

对通过阶段一的 5 个模型执行阶段二的组件代码生成 + 前向形状检查：

| 模型 | 组件生成 | 形状门 | 失败原因 |
|------|---------|--------|---------|
| DLinear | 4/4 | 3过/1败 | trend/seasonal linear：`nn.Linear(96,24)` 搭配 `permute`，输入 `(B,L,C)` 下最后一维为 C=7 而非 L=96，矩阵乘维度错误 |
| NLinear | 3/3 | 3过/0败 | 全部通过 |
| iTransformer | 3/3 | 3过/0败 | 全部通过 |
| TSMixer | 3/3 | 2过/1败 | output_head 同上：Linear 输入维错误 |
| PatchTST | 4/5 | 4过/0败/1跳 | TransformerEncoder 超时未完成 |

主要发现：DLinear/TSMixer 的线性层组件中，LLM 反复产出 `nn.Linear(L, H)` + `permute` 的模式——定义 Linear 用 seq_len 做输入维度，再 permute 试图让 L 落在最后一维，但 permute 后的实际布局是 `(B,L,C)`，最后一维为 C 而非 L，导致矩阵乘维度错误。该问题在旧框架中未暴露，因为旧框架阶段一 contract 较粗糙，组件的输入形状不同。

---

## 待处理问题

| 优先级 | 问题 | 说明 |
|--------|------|------|
| 高 | stage1-stage2 contract 对齐检查过于严格 | `fwm_component_contract` 要求提案与分段表 contract 逐字一致，但两者因 glue 段隔开本可合理不同 |
| 高 | nn.Linear(L,H) + permute 模式 | LLM 习惯的 Linear 定义方式与实际数据布局不匹配 |
| 中 | 跨组件状态总线 | LLM 声明 provides 但代码未保存属性 |
| 中 | 分支拓扑 | 线性链无法表达并行计算路径 |
| 中 | reshape[-1] 语义漂移 | 索引切片被替换为全展平 |