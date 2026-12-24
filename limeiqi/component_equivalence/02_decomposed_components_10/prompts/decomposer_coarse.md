# 粗粒度固定槽位组件实现

模型：{model_name}

源码：
{source_code}

粗粒度规划：
{plan}

请严格实现固定槽位的粗粒度组件：
`preprocessing`、`embedding_tokenization`、`encoder`、`decoder`、`postprocessing`。

要求：
- 所有槽位都要在 components 中出现，可为 no_op。
- no_op 组件必须真实实现透传或明确的恒等张量操作，不可伪造网络参数。
- 每个组件的输入输出契约必须可与相邻槽位匹配；无法匹配时在 forward_mappings 中显式声明 adapter。
- weight_mapping 应以原模型 state_dict key 或可复现的权重来源为准；no_op 可为空。
- forward_mappings 要完整覆盖实际 forward，不允许只给 happy path。
- 对 residual、并联和重排接线要写清楚。
- 不注入已有组件池，不为了跨模型相似性改写计算语义。
- 组件粒度保持粗粒度，不要把槽位内部机制继续拆成大量叶子组件。

输出 JSON：
- files：可独立加载的组件源码文件。
- components：组件工件及契约、权重映射。
- forward_mappings：装配和接线步骤。
- notes：歧义、未覆盖分支和 adapter。

{memory_section}
