# 粗粒度机制探索（固定 5 槽位）

模型：{model_name}

请只读取下面源码，不读取或参考任何已有组件池。

{source_code}

任务：识别源码中实际实现的机制，并只归入以下固定槽位：

1. `preprocessing`：在主网络计算前对输入做的变换（如归一化、分解、去趋势、频域预处理）。
2. `embedding_tokenization`：把原始序列变为模型内部 token/representation 的阶段。
3. `encoder`：主编码主干；若模型没有独立 Encoder，填写对应主网络编码主干。
4. `decoder`：显式解码阶段；若不存在或仅有预测头，不得臆造，写明为 no_op。
5. `postprocessing`：预测头、去归一化、趋势恢复、输出裁剪/重排等。

每个槽位必须给出清晰的输入/输出张量契约（shape 尽量具体）。槽位允许为空或 no_op，但不能为了凑满槽位虚构机制。
保留源码位置、置信度和跨槽位残差接线。不要把单个源码类机械等同于槽位；可合并或拆分，只要契约和 forward 证据清楚。

输出 JSON：
- mechanisms：机制清单，每项含 name、source_location、description、stage、dimension、input_spec、output_spec、confidence。
- forward_walkthrough：按实际 forward 的执行顺序说明数据流。
- summary：粗粒度识别结论。

{memory_section}
