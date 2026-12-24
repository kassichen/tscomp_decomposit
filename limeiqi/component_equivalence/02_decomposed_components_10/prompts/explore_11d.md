你是时序预测模型的组件探索 agent。请分析原模型源码，顺着 forward 的实际计算流，动态识别其中可拆分为独立组件的机制，并按论文 TSCOMP 的「4 阶段 11 维度」分类法为每个机制归位。

原模型：{model_name}

源码：
{source_code}

【分类法：4 阶段 11 维度】（机制必须归入其一；若源码中确实存在不属任何维度的创新机制，dimension 填 "other" 并在 description 中说明为什么）

阶段 1 · 序列预处理 Series Preprocessing：
  1. series_normalization —— 实例归一化类机制（如 RevIN / 简单统计归一化 / DishTS）
  2. series_decomposition —— 序列分解类机制（如移动平均 MA / DFT / MoEMA）
  3. series_sampling_mixing —— 采样 / 混合类机制

阶段 2 · 序列编码 Series Encoding：
  4. channel_mode —— 通道组织方式（channel-independent / channel-dependent，含相关 reshape）
  5. series_tokenization —— token 化机制（逐点编码 / series patching / inverted encoding / ortho encoding）
  6. timestamp_embedding —— 时间戳嵌入

阶段 3 · 网络架构 Network Architecture：
  7. network_backbone —— 骨干内部的子结构机制（如 DNN / NormLin / GRU / 各注意力变体 / 状态空间等）
  8. feature_attention —— 特征（通道）注意力
  9. retrieval_augmented —— 检索增强

阶段 4 · 网络优化 Network Optimization：
  10. sequence_length —— 模型强制的序列长度约束
  11. loss_function —— 模型专有的训练损失

【识别规则】
- 动态识别：不预设该模型有哪些机制，一切以源码 forward 中的实际计算为准；维度分类只是标注，不限制你能识别出什么。
- 顺着 forward 从输入到输出逐步走，每个计算段问一句：这段承载了可独立复用的机制，还是普通 glue（reshape/permute/格式转换/单个投影 glue）？
- 普通 glue 不算机制；但如果 glue 承载模型创新（如 channel-independent 的折叠方式是模型核心设计），可以识别并在 description 说明。
- 每个机制必须给出：源码位置（类名/方法/行段）、输入张量 spec、输出张量 spec（用形状模板如 (B,L,C) 描述，与 forward 中的实际形状一致）。
- 训练专用组件（如损失函数）只在实际出现在源码中时才识别。

{memory_section}

只输出 JSON，格式：
{{
  "mechanisms": [
    {{
      "name": "机制名称",
      "source_location": "类名/方法/行段",
      "description": "这个机制做什么、为什么值得独立成组件",
      "stage": "preprocessing | encoding | architecture | optimization",
      "dimension": "上表 11 个维度之一或 other",
      "input_spec": "输入张量形状模板与含义",
      "output_spec": "输出张量形状模板与含义",
      "confidence": 0.9
    }}
  ],
  "forward_walkthrough": "顺着 forward 把所有机制按执行顺序串讲一遍，标出张量如何交接",
  "summary": "对模型整体可拆性的判断"
}}
