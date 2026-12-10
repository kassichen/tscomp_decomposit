# 阶段三实现方案（实例化 + 装配 + 灌权重 + 数值验证）

> 目标：把阶段二 LLM 生成的组件（类）实例化，按 forwardMappings 动态装配回完整模型 f_c，
> 灌入原模型 checkpoint 权重（实验组），跑端到端 allclose + 组件级 golden 两条数值判据。

## 数据流

```
workspace(类) ──instantiate──▶ instances(实例) ──assemble──▶ f_c(装配模型)
                                        │
proposal.weight_keys ──align──▶ mapping ──load_weights──▶ f_c 已灌权重
                                        │
原模型 M ──capture_golden(挂 hook)──▶ {g_k} ──run_component_golden──▶ 漂移表
原模型 M vs f_c ──run_end2end──▶ 端到端 allclose
```

## 方法清单（作用 / 输入 / 输出）

### 0. 数据结构（修改 artifacts.py）
- `ForwardMapping.op: list[dict] | None`（新增）：glue 段的可执行操作列表，组件段为 None。
  - `{"op":"permute","dims":[0,2,1]}`、`{"op":"reshape","shape":["B","C","Np","d"]}`

### 1. 阶段二 glue 结构化（修改 llm_stage2.py）
- `_fwm_user(proposal, failures)`：prompt 要求 glue 段输出结构化 op（permute 给 dims、reshape 给 shape），组件段 op=null。
- `_parse_forward_mappings(obj)`：解析 glue 的 op。

### 2. 实例化（新增 stage3.py）
- `instantiate_components(workspace, configs) -> (instances, report)`
  - 作用：`cls(configs)` 把类实例化，统计 params，失败记 None。
  - 输入：`workspace`(name→类)、`configs`；输出：`instances`(name→实例|None)、`report`(每组件 {params, ok, error})

### 3. 装配（新增 assemble.py）
- 类 `AssembledModel(nn.Module)`：
  - `__init__(instances, forward_mappings, configs)`：组件挂成子模块，保存装配分段表
  - `forward(x)`：按 forwardMappings 顺序，组件段调组件、glue 段执行 op
  - `_apply_glue(op_list, x)`：执行 permute/reshape（reshape 符号 dims 用 configs 解析）
- `assemble(instances, forward_mappings, configs) -> AssembledModel`

### 4. 灌权重（stage3.py）
- `align_weight_keys(weight_keys, instance_keys) -> dict | None`
  - 作用：原模型 key → 组件内部 key 前缀对齐（直接匹配 / 去公共前缀匹配）。
  - 注：阶段一二已约束权重结构，正常情况应能直接对齐。
- `load_weights_into_components(checkpoint_path, instances, proposal) -> result`
  - 作用：从 checkpoint 提取各组件权重，灌进实例。
  - 输出：`{组件名: {aligned, missing, unexpected, loaded}}`

### 5. 数值验证（stage3.py）
- `run_end2end_generic(original_model, assembled_model, x) -> {max_abs_diff, max_rel_err, pass}`
  - 端到端 allclose（Step 1，不需要 hook）
- `determine_hook_points(proposal) -> dict`：从 weight_keys 公共前缀反推 hook 子模块路径
- `capture_golden(model, hook_points, x) -> {子模块名: Tensor}`：挂 forward_hook 捕 golden 中间张量
- `run_component_golden_generic(original_model, instances, proposal, x) -> list[dict]`
  - 组件级 golden（Step 2，挂钩子），产漂移表

## 文件改动

| 文件 | 动作 | 内容 |
|---|---|---|
| framework/artifacts.py | 修改 | ForwardMapping 加 op |
| framework/llm_stage2.py | 修改 | glue 结构化（_fwm_user + _parse_forward_mappings） |
| decompositions/patchtst/assemble.py | 新增 | AssembledModel + assemble |
| decompositions/patchtst/stage3.py | 新增 | 实例化 + 灌权重 + 验证 |

## 决策点

- glue 走方案 A（LLM 输出结构化 op）。
- 权重对齐：阶段一二已约束权重结构，预期直接对齐；对不上则标记"结构不忠实"。
- 对照组（ctrl）行为等价验证暂缓（item 5）。
