# 两对照实验报告 —— exp 组

## 阶段一 Decomposition Proposal

| 组件 | 槽位 | role | weight_keys 数 | source_module |
|---|---|---|---|---|
| instance_norm | normalization | implement-new | 0 | inline |
| channel_independence | channel_adaptation | implement-new | 0 | inline |
| patch_embedding | embedding | implement-new | 2 | patch_embedding |
| transformer_encoder | backbone | implement-new | 37 | encoder |
| flatten_head | output_head | implement-new | 2 | head |
| reverse_channel | reverse_adaptation | implement-new | 0 | inline |
| denorm | reverse_norm | implement-new | 0 | inline |

- 权重覆盖：**41/41** key 已划分

> **说明**：阶段一 LLM 读源码识别机制、规划出组件划分。上表列出每个组件的名称、槽位、role、对应原模型子模块（source_module，inline 表示内联代码）及拥有的权重 key 数；权重覆盖 N/N 表示原模型所有参数都被划分到某个组件。

## 阶段二 Component Implementation

| 组件 | 参数数 | 确定性检查 | 结果 |
|---|---|---|---|
| instance_norm | 0 | 4/4 | PASS |
| channel_independence | 0 | 4/4 | PASS |
| patch_embedding | 0 | 4/4 | PASS |
| transformer_encoder | 0 | 4/4 | PASS |
| flatten_head | 0 | 4/4 | PASS |
| reverse_channel | 0 | 4/4 | PASS |
| denorm | 0 | 4/4 | PASS |

**forwardMappings 确定性检查**

| 检查 | 结果 |
|---|---|
| fwm_slot | OK |
| fwm_component | OK |
| fwm_glue | OK |
| fwm_glue_op | OK |
| fwm_glue_shape | OK |
| fwm_coverage | OK |
| fwm_contract_chain | OK |
| fwm_boundary | OK |
| fwm_component_contract | OK |
| fwm_state | OK |
| fwm_state_declared | OK |

> **说明**：阶段二 LLM 按阶段一的组件声明生成每个组件的代码（.py 文件），由确定性检查（语法/导入/注册）把关，LLM 不能绕过；同时生成 forwardMappings——原模型 forward 每一段映射到组件或 glue 的装配分段表（见下一节）。

## 阶段二 forwardMappings

| forward 段 | 槽位 | 组件 |
|---|---|---|
| instance_norm | normalization | instance_norm |
| channel_independence | channel_adaptation | channel_independence |
| patch_embedding | embedding | patch_embedding |
| transformer_encoder | backbone | transformer_encoder |
| flatten_head | output_head | flatten_head |
| reverse_channel | reverse_adaptation | reverse_channel |
| denorm | reverse_norm | denorm |

> **说明**：这张表是「原模型 forward 每一步 → 谁负责」的装配分段表。列表顺序 = 装配顺序；`组件` 为空表示该段是 glue（只做 reshape/permute 这类纯形状变换，不算组件），装配时由 glue 的 op 操作把相邻组件接起来。

## 阶段三 数值验证

> **说明**：阶段三把组件实例化、按 forwardMappings 装配回完整模型、加载原模型权重，再做两条数值验证——端到端 allclose（Step 1，整体是否等价）+ 组件级参考（Step 2，逐组件定位漂移）。

### 实例化

| 组件 | 参数数 | 结果 |
|---|---|---|
| channel_independence | 0 | OK |
| denorm | 0 | OK |
| flatten_head | 147552 | OK |
| instance_norm | 0 | OK |
| patch_embedding | 2048 | OK |
| reverse_channel | 0 | OK |
| transformer_encoder | 265216 | OK |

### 加载权重

| 组件 | aligned | loaded | 说明 |
|---|---|---|---|
| instance_norm | True | True | OK |
| channel_independence | True | True | OK |
| patch_embedding | True | True | OK |
| transformer_encoder | True | True | OK |
| flatten_head | True | True | OK |
| reverse_channel | True | True | OK |
| denorm | True | True | OK |

### 端到端 allclose（Step 1）

- 判据 `allclose(1e-5/1e-4)`：**FAIL**
- max|Δ| = 2.791e+00
- 最大相对误差 = 9.220e+02

### 组件级参考漂移表（Step 2）

| 组件 | maxΔ | 结果 | 说明 |
|---|---|---|---|
| patch_embedding | 0.000e+00 | PASS |  |
| transformer_encoder | 0.000e+00 | PASS |  |
| flatten_head | 0.000e+00 | PASS |  |

> 注：inline 组件（如 norm/denorm）在原模型中是内联代码、没有独立子模块，无法挂 forward_hook 做组件级验证，故不在本表内；其语义漂移由端到端 FAIL 的报错暴露（如 `statistics not set`）。

## 结果说明

### 指标含义

- **端到端 allclose（Step 1）**：把组件按 forwardMappings 重新装配成 f_c，与原模型 M 在相同权重、相同输入下比较输出。FAIL 说明重组后与原模型数值不等价（拆解引入语义漂移）。
- **组件级参考漂移表（Step 2）**：逐组件比较「组件输出」vs「原模型对应段的参考中间张量」。PASS = 该组件逐位忠实（max|Δ|=0）；FAIL = 该组件接口失配或机制实现有偏差。
- **权重 aligned**：组件参数结构（key/形状）能否与原模型一一对应；aligned=True 表示权重可直灌。

### 本次结果摘要

- 组件级参考：3 个组件逐位 PASS，0 个组件 FAIL。
- 权重加载：7/7 组件 aligned。
- 端到端：FAIL（max|Δ|=2.791400909423828，存在数值漂移）。

### 常见失败模式

- **statistics not set**：norm/denorm 被拆成两个组件，统计量（mean/stdev）无法跨组件传递，反标准化失效（inline 代码拆成组件时常见的语义断裂）。
- **shape 失配（如 7 vs 14、7 vs 96）**：forwardMappings 的 glue 操作（permute/reshape）与组件 forward 的输入形状不一致——LLM 的装配分段表和组件实现接口没对齐。

## 结论

- 端到端等价 **未通过**（存在语义漂移），组件级漂移表见上，可定位漂移来源。
