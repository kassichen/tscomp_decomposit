"""忠实复现 limeiqi 的三步 coarse 拆解流水线，用于与我们的 TSCOMP 框架公平对比。

- 完全沿用 limeiqi 的原始 prompt（prompts/*_coarse.md）与 schema（schemas.py）
- 输入换成我们 zoo 的 5 个模型源码，保证与 TSCOMP 框架输入一致
- 同一个 LLM 客户端 / 配置（temperature=0.0），控制 LLM 变量
- 无 repair 循环、无形状门、无自动装配表 —— 保持 limeiqi「一次生成」的本质
- 每步仅做 JSON 解析容错（pydantic 校验 + 最多 1 次重问），等价于结构化输出约束

用法：
    D:/miniconda/envs/cfm/python -u limeiqi_repro/run_limeiqi_repro.py
"""

from __future__ import annotations

import importlib
import json
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "limeiqi" / "component_equivalence" / "02_decomposed_components_10"))

import typing
from pydantic import BaseModel

from framework.llm import LLMClient, extract_json  # noqa: E402
from schemas import DecomposerOutput, ExploreOutput, PlannerOutput  # noqa: E402
from zoo.run_llm import source_files_for  # noqa: E402

PROMPTS = ROOT / "limeiqi" / "component_equivalence" / "02_decomposed_components_10" / "prompts"
OUT = ROOT / "limeiqi_repro" / "runs"
MODELS = ["tsmixer", "dlinear", "nlinear", "patchtst", "itransformer"]


def load_prompt(name: str) -> str:
    return (PROMPTS / f"{name}.md").read_text(encoding="utf-8")


def _coerce_value(v, ann):
    """把约束解码本应强制的类型对齐到 schema：list/dict 压成字符串。"""
    origin = typing.get_origin(ann)
    args = typing.get_args(ann)
    if origin is typing.Union:
        non_none = [a for a in args if a is not type(None)]
        if len(non_none) == 1:
            return _coerce_value(v, non_none[0])
        return v
    if ann is str:
        if isinstance(v, str):
            return v
        if isinstance(v, list) and all(isinstance(x, str) for x in v):
            return "\n".join(v)
        return json.dumps(v, ensure_ascii=False)
    if origin is list and args:
        if isinstance(v, list):
            return [_coerce_value(x, args[0]) for x in v]
        return v
    if isinstance(ann, type) and issubclass(ann, BaseModel) and isinstance(v, dict):
        return coerce_schema(v, ann)
    return v


def coerce_schema(obj: dict, schema_cls) -> dict:
    fields = schema_cls.model_fields
    for k, v in list(obj.items()):
        if k in fields:
            obj[k] = _coerce_value(v, fields[k].annotation)
    return obj


def _as_list(v):
    """dict 按 key 展开成 list；str 按逗号拆成 list；已是 list 原样返回。"""
    if isinstance(v, list):
        return v
    if isinstance(v, dict):
        out = []
        for k, val in v.items():
            if isinstance(val, dict):
                item = {"name": k, **val}
            elif isinstance(val, list):
                item = {"name": k, "disposition": val[0] if val else "implement_new"}
            else:
                item = {"name": k, "disposition": str(val)}
            out.append(item)
        return out
    if isinstance(v, str):
        parts = [s.strip() for s in v.replace("，", ",").split(",") if s.strip()]
        return parts if parts and parts != ["none"] else []
    return v if v is not None else []


def normalize_planner(obj: dict) -> dict:
    """把 LLM 常见的字段别名/结构偏差归一化到 PlannerOutput schema。"""
    comps = _as_list(obj.get("components"))
    for c in comps:
        if isinstance(c, dict):
            c["weight_source"] = _as_list(c.get("weight_source", []))
            if "name" not in c:
                c["name"] = c.get("slot", "")
    obj["components"] = comps
    obj["dispositions"] = _as_list(obj.get("dispositions", []))
    fp = obj.get("forward_plan", [])
    if isinstance(fp, dict):
        if "assembly_order" in fp:
            fp = [{"order": i + 1, "component": str(c)} for i, c in enumerate(fp["assembly_order"])]
        else:
            fp = _as_list(fp)
    if isinstance(fp, list):
        for s in fp:
            if isinstance(s, dict):
                if "order" not in s and "step" in s:
                    s["order"] = s.pop("step")
                if "component" not in s:
                    s["component"] = s.get("source", "")
    obj["forward_plan"] = fp
    rej = obj.get("rejected", [])
    if isinstance(rej, dict):
        rej = [{"name": k, "reason": str(v)} for k, v in rej.items()]
    if isinstance(rej, list):
        for r in rej:
            if isinstance(r, dict) and "name" not in r:
                r["name"] = r.get("mechanism", "")
    obj["rejected"] = rej
    return obj


def call_schema(client: LLMClient, prompt: str, schema_cls):
    """复现 AnthropicSDKClient.generate(prompt, schema=...) 的结构化输出。

    通过把 JSON Schema 注入 prompt + 字段别名归一化，等价模拟约束解码。
    """
    json_schema = json.dumps(schema_cls.model_json_schema(), ensure_ascii=False)
    full_prompt = (
        prompt
        + "\n\n[你必须严格只输出一个 JSON 对象，且完全符合以下 JSON Schema 的字段名与类型"
          "（字段类型该是 list 就必须是数组，不要输出字符串或用逗号分隔；不要输出 Markdown 围栏或任何解释）：\n"
        + json_schema + "\n]"
    )
    last_err = None
    for attempt in range(2):  # 1 次解析容错，不是 repair 循环
        raw = client.complete("", full_prompt)
        try:
            obj = extract_json(raw)
            if schema_cls is PlannerOutput:
                obj = normalize_planner(obj)
            obj = coerce_schema(obj, schema_cls)
            return schema_cls.model_validate(obj), raw
        except Exception as e:  # noqa: BLE001
            last_err = f"{type(e).__name__}: {e}"
            if attempt == 0:
                full_prompt += "\n[上次输出不符合 schema，请严格按字段名和类型重新输出。]\n"
    raise RuntimeError(f"结构化输出失败: {last_err}")


def run_one(name: str, client: LLMClient) -> dict:
    t0 = time.time()
    entry = importlib.import_module(f"zoo.decomp.{name}")
    source_files, model_name = source_files_for(name)
    source = "\n\n".join(f"# ===== {k} =====\n{v}" for k, v in source_files.items())

    run_dir = OUT / name
    run_dir.mkdir(parents=True, exist_ok=True)
    out = {"model": entry.NAME, "key": name, "stage": "init", "error": "",
           "explore": None, "plan": None, "dec": None, "seconds": 0}

    try:
        # Step 1 explore
        out["stage"] = "explore"
        p = load_prompt("explore_coarse").format(
            model_name=entry.NAME, source_code=source, memory_section="")
        explore, raw = call_schema(client, p, ExploreOutput)
        out["explore"] = explore.model_dump()
        (run_dir / "01_explore.json").write_text(json.dumps(out["explore"], ensure_ascii=False, indent=2), encoding="utf-8")

        # Step 2 planner
        out["stage"] = "planner"
        p = load_prompt("planner_coarse").format(
            model_name=entry.NAME, source_code=source,
            explore_result=json.dumps(explore.model_dump(), ensure_ascii=False, indent=2),
            memory_section="")
        plan, _ = call_schema(client, p, PlannerOutput)
        out["plan"] = plan.model_dump()
        (run_dir / "02_plan.json").write_text(json.dumps(out["plan"], ensure_ascii=False, indent=2), encoding="utf-8")

        # Step 3 decomposer
        out["stage"] = "decomposer"
        p = load_prompt("decomposer_coarse").format(
            model_name=entry.NAME, source_code=source,
            plan=json.dumps(plan.model_dump(), ensure_ascii=False, indent=2),
            memory_section="")
        dec, _ = call_schema(client, p, DecomposerOutput)
        out["dec"] = dec.model_dump()
        (run_dir / "03_decomposition.json").write_text(json.dumps(out["dec"], ensure_ascii=False, indent=2), encoding="utf-8")

        code_dir = run_dir / "code"
        code_dir.mkdir(exist_ok=True)
        for f in dec.files:
            fp = code_dir / f.path
            fp.parent.mkdir(parents=True, exist_ok=True)
            fp.write_text(f.content, encoding="utf-8")
        out["stage"] = "done"
    except Exception as e:  # noqa: BLE001
        out["error"] = f"{type(e).__name__}: {e}"
        out["traceback"] = traceback.format_exc()[-1200:]

    out["seconds"] = round(time.time() - t0, 1)
    (run_dir / "report.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    return out


def main():
    import sys
    selected = [a for a in sys.argv[1:] if a in MODELS] or MODELS
    client = LLMClient()
    print(f"[limeiqi-repro] LLM={client.model} provider={client.provider} temp={client.temperature}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    results = []
    for name in selected:
        r = run_one(name, client)
        results.append(r)
        dec = r["dec"] or {}
        print(f"[{r['model']}] stage={r['stage']} "
              f"files={len(dec.get('files', []))} comps={len(dec.get('components', []))} "
              f"fwm={len(dec.get('forward_mappings', []))} "
              f"{r['seconds']}s" + (f"  ERR={r['error']}" if r["error"] else ""), flush=True)
    if selected == MODELS:
        (OUT / "summary.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
