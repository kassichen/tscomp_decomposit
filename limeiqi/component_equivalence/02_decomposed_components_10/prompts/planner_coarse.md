# 粗粒度固定槽位规划

模型：{model_name}

源码：
{source_code}

探索结果：
{explore_result}

请为每个固定槽位规划最多一个主组件；只允许以下槽位名：
`preprocessing`、`embedding_tokenization`、`encoder`、`decoder`、`postprocessing`。

规划约束：
- 所有槽位都要出现一次，形式为组件或明确的 `no_op`。
- 一个槽位可以由多个源码对象共同实现，但应规划为一个粗粒度组件。
- 不要为了说明复杂度强行拆细；细粒度留给后续反馈驱动。
- 每个组件必须声明输入、输出和权重来源。
- decoder 不存在时必须是 no_op，不能用预测头冒充 decoder。
- postprocessing 可以包含预测头、逆归一化、残差恢复和输出 reshape。
- 记录槽位之间的接线，包括 residual 分支、并联分支和条件分支。

输出 JSON：
- components：name、dimension、source_location、input_spec、output_spec、weight_source、rationale。
- dispositions：机制处置。
- forward_plan：装配顺序和张量来源。
- rejected：明确拒绝的机制及原因。
- summary。

{memory_section}
