# 待优化清单（TODO）

> 记录当前框架里的已知可优化点。每一项都标注「现状 / 目标 / 涉及文件」，后续按需逐条落地。

---

## 1. Prompt 模板化

- **现状**：prompt 以 f-string 硬编码在 `framework/llm_stage1.py` 的
  `_explore_system/_explore_user/_propose_system/_propose_user/_refine_user` 里，
  改 prompt 必须改代码。
- **目标**：把 prompt 抽到独立文件（纯文本模板或 Jinja2 模板），改措辞/增字段不碰代码。
- **涉及文件**：
  - `framework/llm_stage1.py`
  - 新增 `framework/prompts/`（或 `.j2` 模板文件）
- **做法要点**：
  - 把 system/user 两段拆成模板；变量（源码、evidence、slot schema、粒度规则、pool、concerns）用占位符注入。
  - 保留 `_slot_schema_text()` 等辅助函数，只负责产出模板所需变量。

## 2. 结构化输出（JSON mode / function calling）

- **现状**：手写 `extract_json`（`framework/llm.py`）用正则从文本里抠 JSON，容错靠重试；
  选择手写是为了「零依赖 + 兼容任意 Anthropic 兼容端点」。
- **目标**：改用 API 的结构化输出（JSON mode / tool-calling / response_format），
  让 LLM 直接返回合法 JSON，省去正则解析与大部分重试。
- **涉及文件**：
  - `framework/llm.py`（`extract_json`）
  - `framework/llm_stage1.py`（`explore/propose/refine` 里的 `extract_json(...)` 调用）
- **做法要点**：
  - 优先用 OpenAI-compatible 的 `response_format={"type":"json_object"}` 或 Anthropic 的 tool/structured 输出；
  - 保留 `extract_json` 作为不支持结构化输出端点（如 DeepSeek thinking 模式）的 fallback；
  - 用 JSON Schema 描述 `Evidence`/`Proposal` 的字段，替代 prompt 里的文字格式说明。

## 3. 重试抽成通用装饰器

- **现状**：`explore/propose` 里各写一份 `for _ in range(self.parse_retries + 1): try/except` 循环，
  逻辑重复；`refine` 又是不重试的变体。
- **目标**：抽成通用装饰器，如 `@retry(n=3, on=(ParseError,))`，统一重试策略（次数、异常类型、退避）。
- **涉及文件**：
  - 新增 `framework/retry.py`（或并入 `framework/llm.py`）
  - `framework/llm_stage1.py`（`explore/propose/refine`）
- **做法要点**：
  - 定义明确的异常类型（如 `ParseError`），替代现在笼统的 `except Exception`；
  - 支持可选退避（指数/固定），对 LLM 429/5xx 与解析失败分开处理；
  - `refine` 用 `@retry(n=1, swallow=True)` 之类的配置表达「失败则返回原 proposal」。

---

## 其它（后续可补充）

- ✅ 阶段二 Component Implementation LLM 化（已完成 MVP：`framework/llm_stage2.py`，
  LLM 生成组件代码 + forwardMappings；`decompose_llm.py --group exp|ctrl` 两对照驱动）。
  剩余：组件**实例化**冒烟检查（需构造参数约定，暂只在 import 层面检查）；
  实验组阶段三（按 forwardMappings 通用装配 + 按 weight_keys 灌原权重 → 严格 allclose）；
  对照组阶段三（单独设计验证）。
- 方案 Step 5（多 seed × train/eval 鲁棒性扫描）批量脚本。
- 扩展到论文 Table 11 其它模型（iTransformer / DLinear / TimeMixer 等）。


## slots
- SLOTS 是否应该用 agent 生成 → **否**：按论文 Table 9，槽位是框架固定的接口标准
  （"The slot set remains fixed"），agent 生成的是组件及其到槽位的映射，不是槽位本身。

