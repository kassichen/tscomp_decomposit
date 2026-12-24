"""4 阶段 11 维度 · 从零拆解 harness。

手动编排 explore -> planner -> decomposer 三步，调 minimax（Anthropic 协议），
不跑 filter/register/smoke/reviewer，不注入人工组件池 -> 产出天然隔离的拆解结果。

用法：
    .venv-minimax27/bin/python research/component_equivalence/harness.py --model dlinear
    .venv-minimax27/bin/python research/component_equivalence/harness.py --model patchtst

产物（research/component_equivalence/runs/<model>_<ts>/）：
    01_explore.json   机制清单 + forward 串讲
    02_plan.json      组件计划 + 装配顺序
    03_decomposition.json  组件代码 + 权重映射 + forwardMappings
    code/             组件 .py 文件
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time
from pathlib import Path

from dotenv import load_dotenv
from pydantic import BaseModel

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[0]  # component_equivalence -> TSFactory-search-agent
LS_DIR = REPO_ROOT / "LangGraph" / "LS" / "jmq_v2_stable_tsgym_decomposition"
sys.path.insert(0, str(LS_DIR))
sys.path.insert(0, str(HERE))

from llm_client import AnthropicSDKClient  # noqa: E402
from schemas import DecomposerOutput, ExploreOutput, PlannerOutput  # noqa: E402

load_dotenv(REPO_ROOT / ".env")


def load_runtime_env() -> None:
    """Prefer shell/.env, then fall back to Claude Code's user settings."""
    claude_settings = Path.home() / ".claude" / "settings.json"
    if claude_settings.exists():
        try:
            settings = json.loads(claude_settings.read_text(encoding="utf-8"))
            for key, value in settings.get("env", {}).items():
                os.environ.setdefault(key, str(value))
        except (OSError, json.JSONDecodeError):
            pass

    if not os.environ.get("ANTHROPIC_API_KEY"):
        os.environ["ANTHROPIC_API_KEY"] = os.environ.get(
            "ANTHROPIC_AUTH_TOKEN", ""
        )
    if not os.environ.get("MODEL_NAME"):
        os.environ["MODEL_NAME"] = os.environ.get(
            "ANTHROPIC_MODEL", "MiniMax-M2.7-highspeed"
        )


load_runtime_env()

TSLIB_DIR = HERE / "tslib" / "autoformer"
TSLIB_ROOT = HERE / "tslib"

# 每个条目为按序拼接进源码上下文的文件列表（TSLib 模型依赖 layers/ 多文件）
MODEL_SOURCES = {
    "dlinear": [REPO_ROOT / "models" / "original_models" / "mlp_models" / "dlinear.py"],
    "patchtst": [REPO_ROOT / "models" / "original_models" / "transformer_models" / "patchtst.py"],
    "autoformer": [
        TSLIB_DIR / "Autoformer.py",
        TSLIB_DIR / "layers" / "AutoCorrelation.py",
        TSLIB_DIR / "layers" / "Autoformer_EncDec.py",
        TSLIB_DIR / "layers" / "Embed.py",
    ],
    "timesnet": [
        TSLIB_ROOT / "models" / "TimesNet.py",
        TSLIB_ROOT / "layers" / "Embed.py",
        TSLIB_ROOT / "layers" / "Conv_Blocks.py",
    ],
    "timemixer": [
        TSLIB_ROOT / "models" / "TimeMixer.py",
        TSLIB_ROOT / "layers" / "Embed.py",
        TSLIB_ROOT / "layers" / "Autoformer_EncDec.py",
        TSLIB_ROOT / "layers" / "StandardNorm.py",
    ],
    "itransformer": [
        TSLIB_ROOT / "models" / "iTransformer.py",
        TSLIB_ROOT / "layers" / "Embed.py",
        TSLIB_ROOT / "layers" / "Transformer_EncDec.py",
        TSLIB_ROOT / "layers" / "SelfAttention_Family.py",
    ],
    "nonstationary_transformer": [
        TSLIB_ROOT / "models" / "Nonstationary_Transformer.py",
        TSLIB_ROOT / "layers" / "Embed.py",
        TSLIB_ROOT / "layers" / "Transformer_EncDec.py",
        TSLIB_ROOT / "layers" / "SelfAttention_Family.py",
    ],
    "informer": [
        TSLIB_ROOT / "models" / "Informer.py",
        TSLIB_ROOT / "layers" / "Embed.py",
        TSLIB_ROOT / "layers" / "Transformer_EncDec.py",
        TSLIB_ROOT / "layers" / "SelfAttention_Family.py",
    ],
    "fedformer": [
        TSLIB_ROOT / "models" / "FEDformer.py",
        TSLIB_ROOT / "layers" / "Embed.py",
        TSLIB_ROOT / "layers" / "AutoCorrelation.py",
        TSLIB_ROOT / "layers" / "FourierCorrelation.py",
        TSLIB_ROOT / "layers" / "MultiWaveletCorrelation.py",
        TSLIB_ROOT / "layers" / "Autoformer_EncDec.py",
    ],
    "crossformer": [
        TSLIB_ROOT / "models" / "Crossformer.py",
        TSLIB_ROOT / "layers" / "Embed.py",
        TSLIB_ROOT / "layers" / "Crossformer_EncDec.py",
        TSLIB_ROOT / "layers" / "SelfAttention_Family.py",
    ],
}

DECOMPOSER_MAX_TOKENS = {
    # PatchTST / Autoformer 组件多、代码长，放宽输出上限（需 TSGYM_LLM_STREAM=1 流式）
    "dlinear": 16000,
    "patchtst": 30000,
    "autoformer": 40000,
    "timesnet": 40000,
    "timemixer": 40000,
    "itransformer": 40000,
    "nonstationary_transformer": 40000,
    "informer": 40000,
    "fedformer": 40000,
    "crossformer": 40000,
}


def load_prompt(name: str) -> str:
    return (HERE / "prompts" / f"{name}.md").read_text(encoding="utf-8")


def dump_json(path: Path, payload: dict | BaseModel) -> None:
    if isinstance(payload, BaseModel):
        payload = payload.model_dump()
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def read_source(files: list[Path]) -> str:
    if len(files) == 1:
        return files[0].read_text(encoding="utf-8")
    parts = []
    for f in files:
        parts.append(f"# ========== 源文件：{f.name} ==========\n" + f.read_text(encoding="utf-8"))
    return "\n\n".join(parts)


async def run_decomposition(model_key: str, granularity: str = "fine") -> Path:
    model_name = MODEL_SOURCES[model_key][0].stem  # 主文件名
    display_name = model_name.upper()
    source = read_source(MODEL_SOURCES[model_key])

    run_dir = HERE / "runs" / f"{model_key}_{time.strftime('%Y%m%d_%H%M%S')}"
    run_dir.mkdir(parents=True, exist_ok=True)
    code_dir = run_dir / "code"
    code_dir.mkdir()

    client = AnthropicSDKClient(
        model=os.environ["MODEL_NAME"],
        api_key=os.environ["ANTHROPIC_API_KEY"],
        base_url=os.environ.get("ANTHROPIC_BASE_URL"),
        temperature=0.2,
    )
    tokens = {"input": 0, "output": 0}

    def accumulate(resp) -> None:
        tokens["input"] += resp.input_tokens
        tokens["output"] += resp.output_tokens

    # ---- Step 1: explore ----
    print(f"[harness] {display_name} · step 1/3 explore ...")
    t0 = time.perf_counter()
    suffix = "_coarse" if granularity == "coarse" else "_11d"
    prompt = load_prompt(f"explore{suffix}").format(
        model_name=display_name, source_code=source, memory_section=""
    )
    resp = await client.generate(prompt, schema=ExploreOutput, max_tokens=8000)
    accumulate(resp)
    explore: ExploreOutput = resp.content
    dump_json(run_dir / "01_explore.json", explore)
    print(f"[harness] explore: {len(explore.mechanisms)} mechanisms "
          f"({time.perf_counter() - t0:.0f}s, {resp.input_tokens}/{resp.output_tokens} tok)")

    # ---- Step 2: planner ----
    print(f"[harness] {display_name} · step 2/3 planner ...")
    t0 = time.perf_counter()
    explore_ctx = json.dumps(explore.model_dump(), ensure_ascii=False, indent=2)
    prompt = load_prompt(f"planner{suffix}").format(
        model_name=display_name,
        source_code=source,
        explore_result=explore_ctx,
        memory_section="",
    )
    resp = await client.generate(prompt, schema=PlannerOutput, max_tokens=10000)
    accumulate(resp)
    plan: PlannerOutput = resp.content
    dump_json(run_dir / "02_plan.json", plan)
    print(f"[harness] planner: {len(plan.components)} components "
          f"({time.perf_counter() - t0:.0f}s, {resp.input_tokens}/{resp.output_tokens} tok)")
    for c in plan.components:
        print(f"    - {c.name} [{c.dimension}] weights={c.weight_source}")

    # ---- Step 3: decomposer ----
    print(f"[harness] {display_name} · step 3/3 decomposer ...")
    t0 = time.perf_counter()
    plan_ctx = json.dumps(plan.model_dump(), ensure_ascii=False, indent=2)
    prompt = load_prompt(f"decomposer{suffix}").format(
        model_name=display_name,
        source_code=source,
        plan=plan_ctx,
        memory_section="",
    )
    resp = await client.generate(
        prompt, schema=DecomposerOutput, max_tokens=DECOMPOSER_MAX_TOKENS[model_key]
    )
    accumulate(resp)
    dec: DecomposerOutput = resp.content
    dump_json(run_dir / "03_decomposition.json", dec)
    print(f"[harness] decomposer: {len(dec.files)} files, {len(dec.components)} components "
          f"({time.perf_counter() - t0:.0f}s, {resp.input_tokens}/{resp.output_tokens} tok)")

    # 落盘组件代码
    for spec in dec.files:
        out_path = code_dir / spec.path
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(spec.content, encoding="utf-8")
        print(f"    wrote {out_path.relative_to(run_dir)}")

    meta = {
        "model": display_name,
        "source": str(MODEL_SOURCES[model_key][0]),
        "llm": os.environ["MODEL_NAME"],
        "total_tokens": tokens,
        "prompt_set": (
            "coarse fixed slots"
            if granularity == "coarse"
            else "research/component_equivalence/prompts (4-stage/11-dimension)"
        ),
        "granularity": granularity,
        "pool_isolation": "从零拆：全程未注入任何已有组件池",
    }
    dump_json(run_dir / "00_meta.json", meta)
    print(f"[harness] done -> {run_dir} (total tokens {tokens['input']}/{tokens['output']})")
    return run_dir


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, choices=sorted(MODEL_SOURCES))
    parser.add_argument(
        "--granularity",
        choices=["fine", "coarse"],
        default="fine",
    )
    args = parser.parse_args()
    asyncio.run(run_decomposition(args.model, args.granularity))


if __name__ == "__main__":
    main()
