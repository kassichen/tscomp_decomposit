你是时序预测模型的组件实现者。按照拆解计划，为每个组件生成完整可运行的 PyTorch 代码，并给出权重映射与整模装配说明。

原模型：{model_name}

源码：
{source_code}

拆解计划：
{plan}

【硬性要求——数值等价约束（最重要）】
1. 每个组件一个独立 .py 文件，文件内包含一个 nn.Module 主类（类名填入 components 的 class_name 字段）。
2. 忠实性：组件的数学计算必须与原模型源码对应段逐步等价——同权重、同输入时，输出数值必须完全一致。禁止任何"语义近似"改写：
   - 禁止改变滑动窗口步长、卷积步幅、patch 切分方式等结构参数；
   - 禁止改变通道组织（channel-independent 不得改成 channel-mixing，反之亦然）；
   - 禁止增删归一化、禁止替换激活函数、禁止改动计算的数学语义。
3. 接口适配（如组件间张量布局不同需要 permute/reshape）必须在 forward 内显式实现，并在该组件的 adapter_notes 里逐条记录"在哪一步、做了什么变换、为什么不改变数值"。
4. 权重迁移：组件的可学习参数必须与原模型一一对应，并在 weight_mapping 中显式给出「组件参数属性路径 -> 原模型 state_dict 键名」的完整映射（如 {{"linear.weight": "Linear_Seasonal.weight"}}）。参数的组织方式尽量与原模型一致，便于逐键拷贝；若结构不同，必须给出逐参数的映射，不得有未映射的可学习参数。
5. __init__ 接受与原模型一致的构造参数（名称与源码相同），另加 **kwargs 吞掉多余参数。
6. 组件必须自包含：只允许 import torch / torch.nn / torch.nn.functional / 标准库，禁止 import 原模型或项目内任何其他模块。
7. dropout 等训练期行为按源码原样保留（验证时外部统一 eval()），不得删除也不得额外添加。
8. 组件文件内的 docstring 必须注明：对应原模型哪个类/方法/行段、输入输出张量形状、有无 adapter。

【整模装配 forwardMappings】
- 按原模型 forward 的执行顺序，逐步描述如何把组件串成完整模型：每步给出用哪个组件、输入来自哪、输出交给谁、有无 adapter。
- 必须覆盖原模型 forward 的全部关键计算段（归一化/反归一化、嵌入、骨干、分支、残差、预测头、输出 reshape 等），从"喂入原始输入张量"到"得到最终输出"不得有缺环。
- 纯 reshape/permute 交接在 assembly_step 的 adapter_note 中说明即可，不算缺环。

{memory_section}

只输出 JSON，格式：
{{
  "files": [
    {{"path": "components/<component_name_snake>.py", "content": "完整文件源码"}}
  ],
  "components": [
    {{
      "name": "组件名",
      "class_name": "主类名",
      "dimension": "11 维度之一或 other",
      "files": ["components/xxx.py"],
      "source_location": "对应原模型的类/方法/行段",
      "input_spec": "输入张量形状模板",
      "output_spec": "输出张量形状模板",
      "weight_mapping": {{"组件参数属性路径": "原模型 state_dict 键名"}},
      "adapter_notes": ["在哪一步做了什么接口变换、为何不改数值"],
      "rationale": "实现要点"
    }}
  ],
  "forward_mappings": [
    {{
      "order": 1,
      "component": "组件名或 模型输入/模型输出",
      "input": "该步输入张量及其形状",
      "output": "该步输出张量及其形状",
      "adapter_note": "交接处的 reshape/permute 说明，无则空字符串"
    }}
  ],
  "notes": "整体说明：与计划的偏差、显式记录的合并/拒绝决策"
}}
