# 两对照实验报告 —— exp-mock 组

## 阶段一 Decomposition Proposal

| 组件 | 槽位 | role | weight_keys 数 | source_module |
|---|---|---|---|---|
| Normalization | normalization | implement-new | 0 | inline |
| Tokenization | embedding | implement-new | 2 | inline |
| Backbone | backbone | implement-new | 37 | inline |
| OutputHead | output_head | implement-new | 2 | inline |

- 权重覆盖：**41/41** key 已划分

## 阶段二 Component Implementation

| 组件 | 参数数 | 确定性检查 | 结果 |
|---|---|---|---|
| Normalization | 0 | 3/3 | PASS |
| Tokenization | 0 | 3/3 | PASS |
| Backbone | 0 | 3/3 | PASS |
| OutputHead | 0 | 3/3 | PASS |

**forwardMappings 确定性检查**

| 检查 | 结果 |
|---|---|
| fwm_slot | OK |
| fwm_component | OK |
| fwm_glue | OK |
| fwm_coverage | OK |
| fwm_contract_chain | OK |

## 阶段二 forwardMappings

| forward 段 | 槽位 | 组件 |
|---|---|---|
| norm | normalization | Normalization |
| permute | glue | glue |
| patching+input encoding | embedding | Tokenization |
| encoder | backbone | Backbone |
| reshape+permute | glue | glue |
| flatten head | output_head | OutputHead |
| permute | glue | glue |
| denorm | reverse_norm | Normalization |

## 阶段三 数值验证

_未生成_

## 结论

- 阶段三未运行（`python stage3.py --group exp-mock`）。
