# 研究结论 —— TSCOMP 拆解框架三阶段流程总结

> 目标：用 LLM agent 把模型拆解成组件 → 重组回原模型 → 数值等价验证，判断拆解是否引入语义漂移。

---

阶段一：Decomposition Proposal：生成拆解方案

    1. explore(model) --识别机制（evidence）:把源码全文拼进 prompt,让llm识别出模型由哪几个独立机制组成，每个机制一句话描述。
    2. propose(evidence,pool) --规划组件 ：把模型的主要机制和原模型训练时的权重参数一起作为输入，进一步规划拆成哪几个组件，每个组件叫什么、归哪个槽位、输入输出形状是什么，上个组件输出与下个组件输入之间怎么衔接，每个组件应该有哪些权重参数。
    3. review(proposal) -- 确定性校验 ：对llm拆解出来的组件校验，槽位标签是否在11个规定的里面，对组件的代码来源标签role做检验（implement-new，reuse）
    4. refine(proposal,evidence,concerns) --带问题重新规划: 把未通过的确定性检验提示词和规划组件的输入拼接作为输入，重新规划组件。

    """
    源码(source_files) ──explore(LLM)──▶ Evidence ──propose(LLM)──▶ Proposal
                                                                   │
                                                    review(确定性) 有问题？
                                                     ↓ 是            ↓ 否
                                              refine(LLM 重新规划)   返回 proposal
                                                     └──▶ 再 review
    """


阶段二：LLM Implementation（生成组件代码 + forwardMappings映射表）----

    1. 把规划的拆解方案输入，让llm逐个生成组件代码，同时把代码字符串转成能调用的类，返回一个列表，每个元素是一个类，记录组件的实现情况，包括组件声明，组件代码文件路径，组件名，参数量，检验结果，权重参数映射字典
    2. code_review(): llm评审代码是否准确实现组件机制，返回问题列表
    3. repair(): llm 带问题重新生成代码
    4. contract_checks():确定性检查：语法/导入/注册

    5. 生成映射表：原始模型的forward段和组件的对应关系，generate_forward_mappings(proposal)
    # llm生成forward每段映射， list[ForwardMapping] —— 一个 ForwardMapping 对象的列表，每个对象描述"原模型 forward 的一段映射到哪"
    # forwardmapping: forward段名，功能槽位，组件名，张量约束，glue 可执行操作 op
    6. check_forward_mappings(proposal)： 5 项确定性兜底检查（槽位合法/组件在提案/glue 无组件/覆盖/张量衔接）

    """
    ① implement  →  一次性生成所有组件的候选（Candidate 列表）
    ② 对每个候选：
    contract_checks  →  确定性检查（语法/导入/注册）
    code_review      →  LLM 语义评审 → concerns
    ↓ while 循环（≤ rimpl 轮）：
        只要「检查没过 或 有评审问题」就：
        repair（带问题重新生成代码）→ 再检查 → 再评审
    ③ 返回所有候选
    """


阶段三：装配 + 加载权重 + 组件对照和装配好的模型对比原模型数值验证

    1. 把组件类实例化成对象：instantiate_components(classes, configs)
    2. 按组件顺序表 forwardMappings 顺序串组件 + glue（只做 permute/reshape 的纯形状变换块）组成完整模型 f_c
    3. 用阶段二  weight_map 加载权重（shape 校验 + 严格 key 覆盖校验）load_weights_into_components(checkpoint, instances, proposal, weight_maps)
    4. 在同一模型权重，同一数据集上对比组装好的模型和原模型的输出张量，统计两者间的最大绝对误差，最大相对误差
    5. 逐组件对比，在原模型子模块挂 forward_hook 捕捉中间参考张量，计算组件输出和参考中间张量的最大误差

    """
    workspace(类) ──instantiate──▶ instances(实例) ──assemble──▶ f_c(装配模型)
                                        │
    proposal.weight_keys ──weight_map──▶ 加载权重 ──▶ f_c 已加载权重
                                        │
    原模型 M ──capture_golden(挂 hook)──▶ 参考张量 ──逐组件对比──▶ 漂移表
    原模型 M vs f_c ──run_end2end──▶ 端到端 allclose
    """

