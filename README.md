# TSCOMP 拆解框架 + PatchTST 拆解实例

按论文 *TSCOMP-AGENT: Automated Decomposition and Reassembly of Time Series Forecasting Models via LLM Agents*（ICLR 2027 under review）**第 4–5 页的三阶段拆解架构**（Algorithm 1 / Eq. 3–5）实现的简易框架，并对 TSCOMP 种子池里的 PatchTST 完成一次完整拆解 + 数值等价验证（对应验证方案 `TscompAgentValidation/PATCHTST_DECOMPOSITION_PLAN.md` 的「模式 B」）。

## 目录结构

```
TSCOMP_decomposer/
├── framework/                     # 与模型无关的拆解框架
│   ├── slots.py                   #   11 个功能槽位 schema（论文 Table 9，每个槽位给出输入形状→输出形状）+ 粒度规则
│   ├── artifacts.py               #   三阶段之间传递的数据结构：Evidence/Proposal/ForwardMapping/Candidate 等 + JSON
│   ├── checks.py                  #   确定性验证门：语法/导入/注册/shape/finite/冒烟
│   ├── contracts.py               #   张量形状约束的解析与标准维度符号校验
│   ├── shape_probe.py              #   阶段二形状门：按声明输入形状真跑一遍 forward，比输出形状
│   ├── runlog.py                  #   全过程记录：事件流 + 每版组件代码 + 每次 LLM 往返
│   ├── pipeline.py                #   三阶段流水线骨架（Eq. 3/4/5 的迭代循环，含 refine/repair 闭环）
│   ├── llm.py                     #   LLM 客户端（多协议：Anthropic Messages / OpenAI Chat）+ Mock + JSON 提取
│   ├── llm_stage1.py              #   LLM 驱动阶段一（explore/propose/refine；实验组划分 weight_keys + 覆盖检查）
│   └── llm_stage2.py              #   LLM 驱动阶段二（Agentimp 生成组件代码 + 11 项检查的装配分段表）
├── zoo/                           # 10 模型对比实验：9 个简单模型 + 统一装配/数值检验
│   ├── models/                    #   模型本体（阶段一/二的阅读材料）
│   ├── decomp/                    #   每个模型的参考拆解（组件 + 装配分段表 + 权重映射）
│   ├── runner.py                  #   通用装配器 + 端到端 allclose 检验
│   ├── run_llm.py                 #   对任意模型跑真实 LLM 三阶段拆解（含形状门 + 全过程记录）
│   ├── compare_runs.py            #   跨 run / 跨版本的代码 diff 与过程指标对比
│   ├── make_summary.py           #   生成 10 模型汇总 CSV
│   ├── generated/                 #   每个模型最终生效的组件代码
│   ├── runs/                      #   每次 run 的完整记录（事件流 + 每版代码 + LLM 往返）
│   └── results/                   #   reference_results.json / llm_*.json / summary.csv
├── decompositions/patchtst/       # PatchTST 的具体拆解（本框架的 agent 产出）
│   ├── source_model/              #   源模型副本（models/layers/utils），本项目自包含
│   ├── data/ETTh1.csv             #   训练数据（本地副本）
│   ├── checkpoints/               #   训练好的原模型权重（patchtst_etth1.pt）
│   ├── train.py                   #   自包含训练脚本（训练 source_model 里的 PatchTST）
│   ├── dump_state_dict.py         #   确定性 dump state_dict {key: shape} 清单（权重结构来源）
│   ├── proposal.py                #   人工参考：组件划分 + 各组件的张量形状约束（模式 B 复现 / mock 回放）
│   ├── components/                #   手写组件（人工参考实现，兼作阶段二「同槽位参考实现」输入）
│   │   ├── normalization.py       #     RevIN 无 affine（对齐 forecast 内联代码）
│   │   ├── tokenization.py        #     Series Patching + Input Encoding
│   │   ├── backbone.py            #     CI Self-Attention Encoder
│   │   └── output_head.py         #     FlattenHead
│   ├── generated_components/      #   阶段二 LLM 生成的组件代码（exp/ctrl 两组）
│   ├── reassemble.py              #   按槽位装配 f_c（Eq. 7 配置 c）+ 权重映射表
│   ├── verify.py                  #   数值等价验证（端到端 + 组件级 golden 漂移表 + 梯度一致性）
│   ├── decompose.py               #   模式 B 驱动：三阶段流水线（人工组件）+ 数值验证
│   ├── decompose_llm.py           #   ★ 两对照实验驱动：LLM 阶段一 + LLM 阶段二（--group exp|ctrl）
│   ├── llm_proposal.py            #   读 PatchTST 源码 + 构建 LLM 阶段一
│   ├── test_end2end.py            #   独立等价测试入口（Step 1/2/4，退出码 0/1）
│   ├── test_gradient.py           #   独立梯度一致性测试（Step 4，退出码 0/1）
│   └── fixtures/                  #   拆解产物：model_queue / component_manifest / forward_mappings / llm_* / state_dict_shapes
└── reports/
    └── patchtst_decomposition.md  # 拆解报告（组件清单 + 映射 + 漂移表 + 客观化 Consistency 分）
```

## 三阶段逻辑（对应论文 Algorithm 1）

| 阶段 | 论文对应 | 本框架实现 |
|---|---|---|
| **Decomposition Proposal** | Eq. 3：`Agentexp` 探索 → `Agentplan` 规划 → `Agentplan_rev` 按粒度规则评审迭代（≤ Rp） | `pipeline.DecompositionProposal`；评审为确定性规则（槽位合法、role 合法、backbone 不新增、glue 不算组件） |
| **Component Implementation** | Eq. 4：`Agentimp` 生成候选 → 确定性检查 + `Agentcode_rev` 语义评审，迭代修复（≤ Rimpl） | `pipeline.ComponentImplementation`；验证门 = 语法/导入/注册/shape/dtype/有限性/冒烟（`checks.py`），LLM 不能绕过验证门 |
| **Global Consolidation** | Eq. 5：装配架构上 `ExecCheck` → 失败签名 S → `Agentinteg` 修复迭代（≤ RG）→ verified 池 C* | `pipeline.GlobalConsolidation`；ExecCheck = 灌同一份权重后 f_c(x) vs M(x) `allclose` + 组件级 golden 归因 |

Agent 决策点（explore/propose/implement/resolve）是子类可覆写的接口；PatchTST 的决策产物在 `decompositions/patchtst/` 中给出。

## PatchTST 拆解结果（4 组件 + 3 glue）

| 组件 | 槽位 | 机制 | 权重映射 |
|---|---|---|---|
| Normalization | normalization / reverse_norm | RevIN 无 affine（内联代码 → implement-new，无参数） | — |
| Tokenization | embedding | Series Patching + value/position embedding | `patch_embedding.` → `tokenization.` |
| Backbone | backbone | Channel-Independent Self-Attention Encoder | `encoder.` → `backbone.encoder.` |
| OutputHead | output_head | Flatten + Linear → target_window | `head.` → `output_head.` |

glue（不算组件）：`permute` ×3、channel-independent 的 `reshape+permute`。
Channel-Independent 机制由 glue 结构性达成（reshape 成 B*C），无学习参数，按粒度规则不拆组件。

## 两对照实验（LLM 真 agent 拆解）

> 目的：验证「把权重结构信息给不给 agent」对拆解忠实度的影响。

| | 实验组 `--group exp` | 对照组 `--group ctrl` |
|---|---|---|
| 阶段一 | 划分每个组件的 `weight_keys`（41 个 key 全覆盖，确定性覆盖检查兜底） | 不划分权重结构 |
| 阶段二 prompt | 输入 `weight_keys + shapes`，约束参数对齐 | 不输入权重结构，自由实现 |
| 阶段三验证 | 灌原权重 → 严格 allclose | 单独设计（暂缓） |

权重结构来源：`dump_state_dict.py` 确定性 dump（实例化模型 → `{key: shape}`，客观事实，非 LLM 提取、非硬编码）；划分（key → 组件）是阶段一 LLM 的 agent 决策。

```bash
cd decompositions/patchtst
python train.py                # （已跑）训练 source_model 里的 PatchTST → checkpoints/patchtst_etth1.pt
python decompose_llm.py --group exp --mock    # 离线回放人工参考，验证两对照全链路
python decompose_llm.py --group exp           # 真实 LLM 实验组
python decompose_llm.py --group ctrl          # 真实 LLM 对照组
```

## 运行（模式 B 人工复现 + 数值验证）

```bash
cd decompositions/patchtst
python decompose.py          # 跑完整三阶段流水线（人工组件），写 fixtures/ 与 reports/
python test_end2end.py        # 独立等价测试 Step 1/2/4（可加 --batch/--seed），退出码 0=等价
python test_gradient.py       # 独立梯度一致性测试 Step 4（--mode train|eval），退出码 0=一致
```

源模型源码已复制到 `decompositions/patchtst/source_model/`（`models/`、`layers/`、`utils/masking.py`），训练数据在 `data/`、训练权重在 `checkpoints/`，本项目自包含、不跨项目引用。第三方包（`reformer_pytorch`/`einops`）仍在 site-packages。

## 验证结果

- 端到端重组等价（RQ2，eval 模式）：`allclose(atol=1e-5, rtol=1e-4)` **通过**，max|Δ| = 0（逐位一致）
- 组件级 golden（RQ1）：5 个检查点全部通过，无漂移
- 梯度一致性（Step 4，train 模式同 RNG 状态）：loss 差 = 0，**37/37 参数梯度逐位一致**（train/eval 双模式均通过）
- 客观化 Consistency 分（对齐论文 0–4）：**4 = 机制完整保留**

## 10 模型对比实验（`zoo/`）

除 PatchTST 外，另实现 9 个简单长程预测模型（Linear / NLinear / DLinear / MLP / GRU / TCN / Transformer / iTransformer / TSMixer），
用同一套装配器与同一判据（`allclose(1e-5,1e-4)`）做两条对照：

- **参考拆解**（人工组件，模式 B）：`python -m zoo.runner` → 10/10 精确等价，max\|Δ\| 全为 0
- **LLM 拆解**（真实 DeepSeek）：`python -m zoo.run_llm --all --run-id <名字>` → 本轮 **6/10 精确等价**；阶段二形状门 33 过 / 0 败，组件形状类错误已被前移消除

每次拆解全过程落盘到 `zoo/runs/<run_id>/`（事件流、每版组件代码、每次 LLM 往返、每轮分段表尝试），
用 `python -m zoo.compare_runs` 做代码级对比。结果表、失败模式分类、成本与框架改动详见
`reports/model_zoo_summary.md`，机器可读汇总在 `zoo/results/summary.csv`，已生成的对比存档在
`reports/run_zoo10_final_versions.md` 与 `reports/run_diff_gate_vs_final.md`。

## 后续

- **形状门已补**（`framework/shape_probe.py`）：按声明形状真跑一遍，失败喂回修复闭环；原生 PatchTST 实验的 11 项检查全过但端到端仍 FAIL（展平维序），见 `reports/model_zoo_summary.md` §7。
- 下一步：glue 的 `-1` reshape 实数推演、Step2 组件级适配改 `permute`、分支装配 fork/join、多 seed 稳定性扫描。
- 对照组阶段三：单独设计验证（组件自由实现、权重结构可能不保）。
- 扩展到论文 Table 11 的其他模型（iTransformer、DLinear、TimeMixer 等）：为每个模型写 `proposal.py` + `components/` + 权重映射即可，框架与验证门复用。
