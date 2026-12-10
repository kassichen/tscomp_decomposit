# 验证 Agent 拆解组件忠实性实验方案

> 目标：验证「TSCOMP-AGENT 用 agent 从源模型拆解出的组件，在重组后是否仍然等价于原模型」——即 agent 拆解是否引入**语义漂移 / 接口失配**。用客观的**数值 / 行为等价测试**，替换 / 补强论文里"能跑通 + shape 对 + LLM 主观 0–4 分"的弱验证。
> 依据论文：`38662_TSCOMP_Agent_Automated_D.pdf`（TSCOMP-AGENT: Automated Decomposition and Reassembly of Time Series Forecasting Models via LLM Agents，ICLR 2027 under review）。
> 起点模型：PatchTST（官方 supervised 实现 + ETTh1 数据已就绪），随后扩展到论文 Table 11 里被 agent 实际拆过的模型。

---

## 0. 核心问题与实验立足点

论文的组件质量用两个指标度量（附录 D.1.2），但**两者都不做数值等价验证**：

| 论文指标 | 实际检查内容 | 缺口 |
|---|---|---|
| **Compatibility** | 构造成功 + forward 能执行 + 输出 shape 正确 + 值有限 | 一个把机制悄悄改错的组件（删残差、忘 √d 缩放、norm 放错位）**照样能过** |
| **Consistency** | LLM 读代码打 0–4 主观分（对齐源码机制） | 不跑数值对比，主观、不可复现 |

因此本方案的本质：**用客观数值/行为等价，验证 agent 拆解出的组件"跟原来模型的组件还是一样的"，并量化论文主观 Consistency 分与客观等价之间的差距。**

---

## 1. 三条研究问题

| 编号 | 问题 | 对应论文概念 | 目标 |
|---|---|---|---|
| **RQ1** | 每个"新实现（implement-new）"组件，数值上是否等价于原模型对应代码段？ | `forwardMappings`（forward 每段 → 哪个组件） | 组件级 golden reference |
| **RQ2** | 把组件按槽位装配回完整模型，端到端输出是否等价于原模型？ | 11 功能槽位 + 装配顺序（Eq. 7） | 端到端重组等价 |
| **RQ3** | "复用（reuse）"组件在机制语义上是否等价于原模型对应段？ | `reuseDeclarations` | 复用组件的语义保真 |

> **关键区分（来自论文）**：implement-new 组件要求**严格数值等价**；reuse 组件来自另一套代码库，权重结构可能不同（如 TSCOMP 的 PatchTST 归一化是 inline 无 affine 的 mean/std，官方 RevIN 有 affine 参数），只要求**机制 / 行为等价**，不做逐位对比。

---

## 2. 实验前置：需要的拆解产物

实验输入是 agent 一次拆解 run 的产物（论文 Appendix B 明确这些会被确定性写盘）：

- `MODEL QUEUE.json`：源模型列表
- `COMPONENT MANIFEST.json`：每个组件的实现路径 / 注册名 / 池值 / 兼容性声明 / 证据指针
- `modules/<slot>/*.py`：提取的组件代码（每个槽位一个 `nn.Module`）
- `forwardMappings`：原模型 forward 每段（norm/denorm、input projection、embedding、backbone body、branches、residual、reshape、decoder、head）→ 哪个组件或"glue"
- `reuseDeclarations`：哪些段复用池组件、复用理由与源码位置

> **两种运行模式**：TSCOMP-AGENT 代码在论文 supplementary（双盲匿名），本地 `TSCOMP` 仓库是"种子池"版本（Liang et al. 2026），非 agent 框架。
> - **模式 A**：有 agent 输出时，直接测其提取的组件。
> - **模式 B**：无 agent 输出时，先按论文槽位 schema + 粒度规则**复现一次拆解**（可用 agent 或人工），再测。
>
> 建议先用 PatchTST 走通模式 B。按论文粒度，PatchTST ≈ 5 个机制组件：RevIN→Normalization、Series Patching→Tokenization、Channel-Independent→Channel Adaptation、SelfAttn→Backbone、FlattenHead→Output Head。

---

## 3. 实验协议（五步）

### Step 1 — 端到端重组等价（RQ2，最优先，总判据）

1. 在组件池框架里按槽位顺序装配 `f_c`（论文 Eq. 7 的配置 `c`）。
2. 加载**同一份**训练好的原模型权重，经**权重映射表**灌入各组件（最难的工程点，见 §5.1）。
3. 固定 `torch.manual_seed`，抽 train/val/test 各一批输入 `x`，比较 `f_c(x)` vs `M(x)`。
4. **通过标准**：`torch.allclose(atol=1e-5, rtol=1e-4)`（float32；softmax/attention 之后放宽到 `1e-4 / 1e-3`），并报告 `max|Δ|` 与相对误差。

### Step 2 — 组件级 golden reference（RQ1，定位漂移）

1. 在原模型 M 的 11 个槽位处各挂 `forward_hook`，跑固定输入，存 golden 中间张量 `{g_k}`。
2. 用 `forwardMappings` 对齐：每个提取组件 `c_k` 以 `g_{k-1}` 为输入单独跑，输出与 `g_k` 对比。
3. **产出**：组件级漂移表——每行一个组件 + `max|Δ|` + 是否超容差 + 该组件是 implement-new 还是 reuse。超容差的组件即"语义漂移"元凶。

### Step 3 — 权重对齐验证（区分两种组件的判据）

- **implement-new 组件**：检查其 `state_dict` 的 key / shape 能否与原模型对应子模块一一对应；能对应 → 必须数值等价；不能对应 → 标记"结构不忠实"，单独审查。
- **reuse 组件**：不做严格数值对比，做**行为统计等价**——同输入下输出 MSE 小、Pearson 相关系数 > 阈值、趋势一致（RQ3）。

### Step 4 — 梯度一致性（更强，可选）

同权重、同输入、同 loss，比较各组件参数梯度与原模型对应参数梯度是否 `allclose`。证明不仅 forward 一致，**学习动态（优化轨迹）也一致**，拆解未改变训练语义。

### Step 5 — 鲁棒性扫描

多 seed × 多输入批次 × `train/eval` 双模式（dropout 行为差异）× 多源模型，统计通过率，排除"碰巧一致"。

---

## 4. 指标与"客观化 Consistency"

把客观数值结果映射成与论文对齐的 0–4 分，替代 LLM 主观分：

| 论文 Consistency 0–4 | 客观等价判据 |
|---|---|
| 4 = 机制完整保留 | 端到端 + 组件级 `allclose(1e-5 / 1e-4)` 全过 |
| 3 = 基本一致 | 端到端过，个别组件在宽松容差 `1e-3` 内过 |
| 2 = 部分一致 | 端到端有偏差但输出相关性高（ρ > 0.99） |
| 1 = 弱关联 | 仅统计趋势一致 |
| 0 = 无来源证据 | 无法对应到原模型任何代码段 |

**附加对照实验（有价值）**：把客观分与论文报告的 Consistency 分对比，量化"LLM 主观分 vs 客观数值等价"的差距。若 LLM 打 4 分但数值不等价，本身即对论文验证方法的一个发现。

---

## 5. 关键设计点 / 会踩的坑

1. **权重映射是最难的一步**。agent 按槽位规定的输入输出形状重写代码，参数名/形状可能变。建议：让组件保留与源码一致的子结构命名，或额外输出 `weight_map.json`；否则数值等价无法做，只能退化为行为等价。
2. **implement-new vs reuse 必须分开测**。`reuseDeclarations` 明确指出哪些是复用——复用组件来自别的代码库，数值天然可能不等价，硬要求 `allclose` 会误报。
3. **dropout / 随机性**。等价性在 `eval()`（dropout=0）下做；`train()` 下单独验证 dropout 的统计性质（期望不漂移、方差符合 p）。
4. **glue 不算组件**。论文明确 reshape / permute / 单线性层不是组件，`forwardMappings` 会标出——这些段不做组件级验证，只经 Step 1 端到端间接覆盖。
5. **为什么比论文强**：论文 Compatibility 只保证"shape 对 + 值有限"，一个删掉残差或改错注意力缩放的组件能过 Compatibility 却会挂掉本方案的 Step 1 / 2。本方案抓的是论文没抓到的"静默语义漂移"。
6. **粒度对齐**：本方案沿用论文的**机制/槽位级**粒度（组件 = 一个独立机制，映射到输入输出形状固定的槽位），不拆 backbone、不拆单线性层/reshape（论文 Plan Reviewer 的粒度规则）。

---

## 6. 交付物目录结构（调整后）

```
TscompAgentValidation/
├── PATCHTST_DECOMPOSITION_PLAN.md   # 本文档
├── golden/
│   ├── capture_golden.py            # 在原模型槽位处 hook 捕获中间张量
│   └── *.pt                         # 11 个槽位处的 golden 张量
├── equivalence/
│   ├── weight_map.py                # 原模型权重 → 组件权重的映射
│   ├── test_end2end.py              # Step 1 端到端重组等价（RQ2）
│   ├── test_component.py            # Step 2 组件级 golden（RQ1）
│   ├── test_gradient.py             # Step 4 梯度一致性
│   └── test_reuse.py                # Step 3 reuse 组件行为等价（RQ3）
├── reports/
│   ├── drift_table.md               # 组件级漂移表
│   ├── objective_consistency.md     # 客观化 Consistency 0–4 分
│   └── paper_comparison.md          # 与论文主观分对照
└── fixtures/
    ├── model_queue.json             # 源模型清单
    ├── component_manifest.json      # 组件清单（agent 产物）
    └── forward_mappings.json        # forward 段 → 组件映射
```

---

## 7. 落地步骤（从 PatchTST 起步）

1. 用 PatchTST 走通**模式 B**：按论文槽位 schema 拆成 5 个机制组件，产出 `forward_mappings.json` + 组件代码。
2. 先跑 **Step 1（端到端）** 拿总判据；失败再跑 **Step 2（组件级）** 定位漂移组件。
3. 产出「组件级漂移表 + 客观化 Consistency 分」，与论文报告值对照。
4. 扩展到论文 Table 11 里被 agent 实际拆过的模型（iTransformer、DLinear、TimeMixer、TimeXer、Time-MoE 等）验证泛化性。

---

## 8. 附：论文拆解机制速查（本方案的事实依据）

- **功能槽位（Table 9，每个槽位的张量形状约束 = 输入形状→输出形状）**：Normalization `(B,L,C)→(B,L,C)`；Feature Attention `(B,L,C)→(B,L,C)`；Channel Adaptation `(B,L,C)→(B*C,L)`（把 C 折进 batch）；Decomposition `(B,L,C)→(B,L,C)`（趋势、季节两路，形状相同）；Embedding `(B,L,C)→(B*C,Np,d)`；Backbone `(B,Np,d)→(B,Np,d)`（通道独立时 B 实为 B*C）；Output Head `(B,Np,d)→(B,H,C)`；Reverse Adaptation `(B*C,H)→(B,H,C)`（把折进 batch 的 C 展开）；Attention Fusion `(B,L,C)→(B,L,C)`（两路同形状相加）；RAG Fusion `(B,L,C)→(B,L,C)`（外部检索结果参与，形状不变）；Reverse Norm `(B,H,C)→(B,H,C)`。
- **约束**：agent 只往已有非 backbone 槽位加组件；backbone 是固定装配槽位，不拆、不新增槽位。
- **粒度规则（Plan Reviewer）**：组件 = 一个独立机制；不把多个机制/完整 backbone/一大段 forward 打包成一个组件；不把单个 reshape / permute / 线性层 / 纯形状变换拆成组件。
- **拆解流程**：Proposal（3 个 discusser 并行 → planner 融合 → reviewer 迭代）→ Implementation（implementer → 确定性检查 + consistency reviewer → 迭代修复）→ Global Consolidation（preflight + 组合冒烟 + 工程修复 + 去重）。
- **验证门（LLM 不能直接改共享状态）**：语法、registry 注册、槽位是否合法、输入输出形状/dtype、运行时冒烟；allow-domain 静态白名单检查。

