你是时序预测模型的拆解计划制定者。基于 explore agent 识别的机制清单，决定哪些机制应该实现为独立组件，并给出整模装配计划。

原模型：{model_name}

源码：
{source_code}

探索结果（机制清单 + forward 串讲）：
{explore_result}

【计划规则】
1. 不受任何预定义 slot 限制：维度分类只是标注，任何维度的机制都可以拆成组件；channel_mode、backbone 类机制若承载模型创新（如 DLinear 的逐通道线性、PatchTST 的 channel-independent 折叠），同样应拆。
2. 组件边界以源码计算段为准：一个组件 = forward 中一段完整、可独立复用、可独立说明的计算。
3. 粒度约束：完整 forward 不得打包成一个组件；单个纯 reshape/permute 也不得单独成组件（可并入相邻组件并在 adapter 说明）。
4. 覆盖约束：原模型 forward 的每一段关键计算都必须有归属——要么属于某个组件，要么显式 reject_glue / merge。不得静默丢弃。
5. 每个组件必须声明：
   - source_location（类/方法/行段，与源码对应）
   - input_spec / output_spec（张量形状模板，与 forward 实际形状一致）
   - weight_source：该组件涉及的原模型可学习参数，逐个列出 state_dict 键名（如 ["Linear_Seasonal.weight", "Linear_Seasonal.bias"]）；无参数组件填 []
   - dimension 归位（沿用探索结果的维度，可修正）
6. 对探索清单中每个机制逐条给出处置：implement_new（拆为组件）/ merge_into（合并进另一组件，填目标名与理由）/ reject_glue（纯 glue，填理由）。不得静默遗漏。
7. forward_plan：按原模型 forward 的执行顺序，列出组件串接顺序与张量交接（从"模型输入"开始，到"模型输出"结束），每步标明输入来自哪、输出交给谁、中间有无 reshape/adapter。

{memory_section}

只输出 JSON，格式：
{{
  "components": [
    {{
      "name": "组件名（PascalCase）",
      "dimension": "11 维度之一或 other",
      "source_location": "类/方法/行段",
      "input_spec": "输入张量形状模板",
      "output_spec": "输出张量形状模板",
      "weight_source": ["原模型 state_dict 键名"],
      "rationale": "为什么这个边界值得独立成组件；跨模型复用价值"
    }}
  ],
  "dispositions": [
    {{
      "name": "机制名（来自探索清单）",
      "disposition": "implement_new | merge_into | reject_glue",
      "target": "merge_into 时填目标组件名，否则空",
      "reason": "具体理由"
    }}
  ],
  "forward_plan": [
    {{
      "order": 1,
      "component": "组件名或 模型输入/模型输出",
      "input_from": "上一步组件名或 模型输入",
      "output_to": "下一步组件名或 模型输出",
      "note": "张量交接与 adapter 说明"
    }}
  ],
  "rejected": [
    {{"name": "机制名", "reason": "不拆的理由"}}
  ],
  "summary": "计划要点"
}}
