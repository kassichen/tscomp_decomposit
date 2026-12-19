"""LLM 客户端：多提供方（Anthropic Messages / OpenAI Chat Completions）兼容。

零第三方依赖，只用标准库 urllib，因此任何兼容端点都能直接接：
  - provider="anthropic" : POST {base}/v1/messages       （DeepSeek /anthropic、Claude、各类中转）
  - provider="openai"    : POST {base}/chat/completions   （DeepSeek、Moonshot、DashScope、SiliconFlow、
                                                          智谱、Ollama、vLLM、one-api/new-api 等）

配置来源优先级（高 -> 低），逐项解析，缺哪项就往下一层找：
  1. 显式参数（--provider / --base-url / --api-key / --model 或代码里传参）
  2. 环境变量 LLM_PROVIDER / LLM_BASE_URL / LLM_API_KEY / LLM_MODEL
     ＋提供方专属变量：OPENAI_BASE_URL / OPENAI_API_KEY、
                       ANTHROPIC_BASE_URL / ANTHROPIC_AUTH_TOKEN
  3. 配置文件 llm_config.json（仓库根目录；可用 LLM_CONFIG 指定路径）
  4. ~/.claude/settings.json 的 env 块（历史兼容；设 LLM_NO_LEGACY=1 可禁用）
  5. 内置默认值（Anthropic 协议 + DeepSeek 端点）

自检（不跑整个实验也能验证连通性，无需安装 torch）：
    python framework/llm.py --check
    python framework/llm.py --check --provider openai --base-url https://newapi.sufe.edu.cn/v1
    python framework/llm.py --print-config
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

# 仓库根目录下的配置文件名（framework/llm.py -> 上两级）
CONFIG_PATH = Path(__file__).resolve().parent.parent / "llm_config.json"

PROVIDERS = ("anthropic", "openai")

DEFAULT_BASE_URL = {
    "anthropic": "https://newapi.sufe.edu.cn/v1",
    "openai": "https://newapi.sufe.edu.cn/v1",
}
DEFAULT_MODEL = {
    "anthropic": "deepseek-v4-flash",
    "openai": "deepseek-v4-flash",
}
# 提供方专属环境变量（按优先级排列）
ENV_FOR_PROVIDER = {
    "anthropic": {
        "base_url": ("ANTHROPIC_BASE_URL",),
        "api_key": ("ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_API_KEY"),
    },
    "openai": {
        "base_url": ("OPENAI_BASE_URL", "OPENAI_API_BASE"),
        "api_key": ("OPENAI_API_KEY",),
    },
}


# --------------------------------------------------------------------------- 配置


@dataclass
class LLMConfig:
    provider: str = "anthropic"
    base_url: str = ""
    api_key: str = ""
    model: str = ""
    max_tokens: int = 8000
    temperature: float = 0.0
    thinking_budget: int | None = None
    timeout: int = 600
    sources: dict = field(default_factory=dict)  # 每项配置的来源，便于排查"为什么连了这里"

    def describe(self) -> str:
        """人读的配置摘要（api_key 只露头尾）。"""
        key = self.api_key or ""
        masked = (f"{key[:6]}...{key[-4:]}(len={len(key)})" if len(key) > 12
                  else ("(空)" if not key else "***"))
        lines = [
            f"provider={self.provider}  model={self.model}",
            f"base_url={self.base_url}",
            f"api_key={masked}  max_tokens={self.max_tokens}  "
            f"temperature={self.temperature}  thinking_budget={self.thinking_budget}",
        ]
        if self.sources:
            lines.append("来源：" + "  ".join(f"{k}<={v}" for k, v in self.sources.items()))
        return "\n".join(lines)


def _read_json(path: str | Path) -> dict:
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8-sig"))
        return data if isinstance(data, dict) else {}
    except Exception:  # noqa: BLE001  文件缺失 / 格式不对都静默忽略
        return {}


def _claude_settings_env() -> dict:
    """读取 ~/.claude/settings.json 的 env 块（历史兼容，Claude Code 存的凭证）。"""
    env = _read_json(Path.home() / ".claude" / "settings.json").get("env", {})
    return env if isinstance(env, dict) else {}


def resolve_config(provider: str = None, base_url: str = None, api_key: str = None,
                   model: str = None, max_tokens: int = None, temperature: float = None,
                   thinking_budget: int = None, timeout: int = None,
                   config_file: str | Path = None) -> LLMConfig:
    """按「显式参数 -> 环境变量 -> 配置文件 -> 默认值」逐项解析出完整配置。

    注意：显式传入的空字符串（如 api_key=""）视为「明确置空」，不再向下回退，
    这样 MockClient 之类的离线场景不会被环境变量里的真 key 污染。
    """
    cfg_file_path = config_file or os.environ.get("LLM_CONFIG") or CONFIG_PATH
    file_cfg = _read_json(cfg_file_path)
    # ~/.claude/settings.json 只作最后兜底；它常存着本机代理地址，排查困难时可关掉：
    #   LLM_NO_LEGACY=1
    legacy_off = os.environ.get("LLM_NO_LEGACY", "").strip().lower() in ("1", "true", "yes", "on")
    legacy = {} if legacy_off else _claude_settings_env()
    sources: dict = {}

    def choose(cli_val, env_names, file_key, legacy_key, default, label):
        """按优先级取值并记录来源，用于 --print-config 排查。"""
        if cli_val is not None:
            sources[label] = "命令行/参数"
            return cli_val
        for n in env_names:
            v = os.environ.get(n)
            if v:
                sources[label] = f"env:{n}"
                return v
        if file_cfg.get(file_key) not in (None, ""):
            sources[label] = f"file:{Path(cfg_file_path).name}"
            return file_cfg[file_key]
        if legacy_key and legacy.get(legacy_key):
            sources[label] = "file:~/.claude/settings.json"
            return legacy[legacy_key]
        sources[label] = "默认值"
        return default

    # ---- provider ----
    prov = str(choose(provider, ("LLM_PROVIDER",), "provider", None, "anthropic", "provider")).strip().lower()
    if prov not in PROVIDERS:
        raise ValueError(f"未知 provider={prov!r}，可选 {PROVIDERS}")
    sources["provider"] = sources.get("provider", "默认值")

    per = ENV_FOR_PROVIDER[prov]

    # ---- base_url ----
    base = choose(base_url, ("LLM_BASE_URL",) + per["base_url"], "base_url",
                  per["base_url"][0], DEFAULT_BASE_URL[prov], "base_url")

    # ---- api_key ----
    key = choose(api_key, ("LLM_API_KEY",) + per["api_key"], "api_key",
                 per["api_key"][0], "", "api_key")

    # ---- model ----
    mdl = choose(model, ("LLM_MODEL",), "model", None, DEFAULT_MODEL[prov], "model")

    def pick(num_val, key_name, default, label):
        if num_val is not None:
            sources[label] = "命令行/参数"
            return num_val
        if file_cfg.get(key_name) is not None:
            sources[label] = f"file:{Path(cfg_file_path).name}"
            return file_cfg[key_name]
        sources[label] = "默认值"
        return default

    budget = (thinking_budget if thinking_budget is not None
              else (None if "thinking_budget" not in file_cfg else file_cfg["thinking_budget"]))
    sources["thinking_budget"] = ("命令行/参数" if thinking_budget is not None
                                  else ("file" if "thinking_budget" in file_cfg else "默认值"))

    return LLMConfig(
        provider=prov,
        base_url=str(base).rstrip("/"),
        api_key=str(key or ""),
        model=str(mdl),
        max_tokens=int(pick(max_tokens, "max_tokens", 8000, "max_tokens")),
        temperature=float(pick(temperature, "temperature", 0.0, "temperature")),
        thinking_budget=(None if budget is None else int(budget)),
        timeout=int(pick(timeout, "timeout", 600, "timeout")),
        sources=sources,
    )


# --------------------------------------------------------------------------- 客户端


class LLMClient:
    """兼容 Anthropic Messages 与 OpenAI Chat Completions 两种协议的客户端。

    对外只暴露 complete(system, user) -> str，上层（llm_stage1/llm_stage2）无需改动。
    """

    def __init__(self, base_url: str = None, api_key: str = None, model: str = None,
                 max_tokens: int = None, temperature: float = None,
                 thinking_budget: int = None, provider: str = None,
                 timeout: int = None, config_file: str | Path = None):
        cfg = resolve_config(
            provider=provider, base_url=base_url, api_key=api_key, model=model,
            max_tokens=max_tokens, temperature=temperature,
            thinking_budget=thinking_budget, timeout=timeout, config_file=config_file,
        )
        self.config = cfg
        # 兼容旧代码直接读这些属性
        self.provider = cfg.provider
        self.base_url = cfg.base_url
        self.api_key = cfg.api_key
        self.model = cfg.model
        self.max_tokens = cfg.max_tokens
        self.temperature = cfg.temperature
        self.thinking_budget = cfg.thinking_budget
        self.timeout = cfg.timeout
        # token 用量累计（并发安全）：用来验证 prompt 前缀缓存是否真的生效
        self._usage_lock = threading.Lock()
        self.usage_totals = {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0,
                             "cache_hit_tokens": 0, "cache_miss_tokens": 0}

    # ---------------------------------------------------------------- 端点
    def _endpoint(self) -> str:
        """按协议拼出完整 URL；用户已写全路径时原样使用。

        兼容两种常见写法：
          base_url 带版本前缀（https://api.deepseek.com/v1、https://x.com/anthropic）
          base_url 只到域名（https://api.openai.com）—— 自动补 /v1
        """
        base = self.base_url.rstrip("/")
        if self.provider == "anthropic":
            if base.endswith("/messages"):
                return base
            if base.endswith("/v1"):
                return base + "/messages"
            # 形如 https://api.deepseek.com/anthropic 或只到域名，都在其后挂 /v1/messages
            return base + "/v1/messages"

        if base.endswith("/chat/completions"):
            return base
        if base.endswith("/v1"):
            return base + "/chat/completions"
        if self._path_of(base) == "":
            return base + "/v1/chat/completions"
        return base + "/chat/completions"

    @staticmethod
    def _path_of(url: str) -> str:
        from urllib.parse import urlparse
        return urlparse(url).path.strip("/")

    def _headers(self) -> dict:
        if self.provider == "anthropic":
            # 同时带 x-api-key 与 Authorization：官方与多数中转各认一种，双写不冲突
            return {
                "x-api-key": self.api_key,
                "authorization": f"Bearer {self.api_key}",
                "anthropic-version": "2023-06-01",
                "content-type": "application/json",
            }
        return {
            "authorization": f"Bearer {self.api_key}",
            "content-type": "application/json",
        }

    # ---------------------------------------------------------------- 请求体
    def _payload(self, system: str, user: str) -> dict:
        if self.provider == "anthropic":
            payload = {
                "model": self.model,
                "max_tokens": self.max_tokens,
                "temperature": self.temperature,
                "system": system,
                "messages": [{"role": "user", "content": user}],
            }
            if self.thinking_budget is not None:
                payload["thinking"] = {"type": "enabled", "budget_tokens": self.thinking_budget}
            return payload

        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": user})
        return {
            "model": self.model,
            "messages": messages,
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
            "stream": False,
        }

    # ---------------------------------------------------------------- 响应解析
    def _parse(self, data: dict) -> str:
        if self.provider == "anthropic":
            if "error" in data:
                raise RuntimeError(
                    f"LLM 返回错误: {json.dumps(data.get('error'), ensure_ascii=False)[:400]}")
            parts = [b.get("text", "") for b in data.get("content", [])
                     if isinstance(b, dict) and b.get("type") == "text"]
            text = "".join(parts).strip()
        else:
            choices = data.get("choices") or []
            if not choices:
                raise RuntimeError(
                    f"响应中没有 choices: {json.dumps(data, ensure_ascii=False)[:400]}")
            content = (choices[0].get("message") or {}).get("content")
            if isinstance(content, list):  # 少数提供方返回分段内容
                content = "".join(p.get("text", "") for p in content if isinstance(p, dict))
            text = (content or "").strip()

        if not text:
            raise RuntimeError(
                "LLM 回复中没有正文（可能被 thinking/reasoning 占满 max_tokens，"
                "或该模型不返回 content）。原始响应片段："
                + json.dumps(data, ensure_ascii=False)[:300])
        return text

    # ---------------------------------------------------------------- 用量统计
    def _record_usage(self, data: dict) -> None:
        """累计 token 用量。DeepSeek 额外返回 prompt_cache_hit_tokens / miss_tokens，
        这是判断「前缀缓存有没有命中」的直接证据（比估算省了多少更可靠）。"""
        u = data.get("usage") if isinstance(data, dict) else None
        if not isinstance(u, dict):
            return
        prompt = u.get("prompt_tokens", u.get("input_tokens", 0)) or 0
        completion = u.get("completion_tokens", u.get("output_tokens", 0)) or 0
        with self._usage_lock:
            self.usage_totals["calls"] += 1
            self.usage_totals["prompt_tokens"] += int(prompt)
            self.usage_totals["completion_tokens"] += int(completion)
            self.usage_totals["cache_hit_tokens"] += int(u.get("prompt_cache_hit_tokens") or 0)
            self.usage_totals["cache_miss_tokens"] += int(u.get("prompt_cache_miss_tokens") or 0)

    def usage_summary(self) -> str:
        """一行用量摘要（没拿到 usage 的提供方只显示调用次数）。"""
        t = self.usage_totals
        prompt = t["prompt_tokens"]
        hit = t["cache_hit_tokens"]
        s = f"[token 用量] 调用 {t['calls']} 次  input {prompt}  output {t['completion_tokens']}"
        if prompt:
            s += f"  前缀缓存命中 {hit} ({hit / prompt * 100:.1f}%)"
        return s

    # ---------------------------------------------------------------- 主入口
    def complete(self, system: str, user: str, temperature: float = None) -> str:
        """发一次对话，返回 assistant 正文。

        temperature：本次调用的采样温度；None 用配置值。修复闭环重试时略微升温，
        否则 temperature=0 会让每次重试产出完全相同的回复，重试等于空转。
        """
        if not self.api_key:
            raise RuntimeError(
                "未设置 API key。任选一种方式配置：\n"
                "  1) 环境变量：export LLM_API_KEY=xxx（或 OPENAI_API_KEY / ANTHROPIC_AUTH_TOKEN）\n"
                "  2) 配置文件：在仓库根目录建 llm_config.json，参考 llm_config.example.json\n"
                "  3) 命令行：--api-key xxx\n"
                f"当前 provider={self.provider}, base_url={self.base_url}")
        url = self._endpoint()
        payload = self._payload(system, user)
        if temperature is not None:
            payload["temperature"] = float(temperature)
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers=self._headers(),
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                raw = resp.read().decode("utf-8", errors="replace")
        except urllib.error.HTTPError as e:
            body = e.read().decode("utf-8", errors="replace")[:600]
            hint = ""
            if e.code in (401, 403):
                hint = "（密钥无效或无权限，检查 api_key / provider 是否匹配）"
            elif e.code == 404:
                hint = f"（路径不存在：确认 base_url 是否该带 /v1，或该端点是否兼容 {self.provider} 协议）"
            elif e.code == 429:
                hint = "（限流，稍后重试或降低并发）"
            raise RuntimeError(f"LLM 请求失败 HTTP {e.code} @ {url}{hint}\n响应: {body}") from e
        except urllib.error.URLError as e:
            raise RuntimeError(
                f"无法连接 {url}：{e.reason}。若使用本地服务（Ollama/vLLM），确认端口已启动；"
                "若在国内网络访问境外端点，检查代理设置。") from e

        try:
            data = json.loads(raw)
        except json.JSONDecodeError as e:
            raise RuntimeError(f"响应不是合法 JSON：{raw[:400]}") from e
        self._record_usage(data)
        return self._parse(data)


class MockClient(LLMClient):
    """离线测试用：按顺序回放预先写好的回复，不真正联网。

    注意：回复顺序与调用顺序绑定（self.idx），因此**不能并发调用**；
    阶段二检测到 MockClient 会自动退回串行执行。
    """

    def __init__(self, responses: list[str]):
        super().__init__(base_url="mock", api_key="", model="mock", provider="anthropic")
        self.responses = responses
        self.idx = 0
        self.calls: list[dict] = []

    def complete(self, system: str, user: str, temperature: float = None) -> str:
        self.calls.append({"system": system, "user": user})
        r = self.responses[self.idx % len(self.responses)]
        self.idx += 1
        return r


# --------------------------------------------------------------------------- 工具


def extract_json(text: str):
    """从 LLM 回复中提取第一个 JSON 对象；容忍 ```json 代码围栏与前后杂文。"""
    text = text.strip()
    fence = re.search(r"```(?:json)?\s*(.*?)```", text, re.DOTALL)
    if fence:
        text = fence.group(1).strip()
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise ValueError("回复中未找到 JSON 对象")
    return json.loads(text[start:end + 1])


# --------------------------------------------------------------------------- CLI


def main(argv: list[str] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m framework.llm",
        description="LLM 接口自检：验证当前配置能否连通并返回正文。",
    )
    parser.add_argument("--check", action="store_true", help="发一次最小请求验证连通性")
    parser.add_argument("--print-config", action="store_true", help="只打印解析出的配置，不联网")
    parser.add_argument("--provider", choices=PROVIDERS, default=None)
    parser.add_argument("--base-url", default=None)
    parser.add_argument("--api-key", default=None)
    parser.add_argument("--model", default=None)
    parser.add_argument("--max-tokens", type=int, default=None)
    parser.add_argument("--temperature", type=float, default=None)
    parser.add_argument("--thinking-budget", type=int, default=None)
    parser.add_argument("--timeout", type=int, default=None)
    args = parser.parse_args(argv)

    try:
        client = LLMClient(
            provider=args.provider, base_url=args.base_url, api_key=args.api_key,
            model=args.model, max_tokens=args.max_tokens, temperature=args.temperature,
            thinking_budget=args.thinking_budget, timeout=args.timeout,
        )
    except Exception as e:  # noqa: BLE001
        print(f"[配置错误] {e}")
        return 2

    print("解析后的配置：")
    print("  " + client.config.describe().replace("\n", "\n  "))
    print(f"  实际请求地址：{client._endpoint()}")
    if "127.0.0.1" in client.base_url or "localhost" in client.base_url:
        print("  [注意] 这是本机地址：确认该本地服务/代理端口已启动（常见于 Clash/Ollama/vLLM）")

    if not args.check:
        print("\n（未指定 --check，仅打印配置。加 --check 可验证连通性）")
        return 0

    t0 = time.time()
    try:
        text = client.complete("你是一个连通性测试端点，只回复用户要求的内容。", "请只回复两个字：正常")
    except Exception as e:  # noqa: BLE001
        print(f"\n[连通性测试] 失败：{e}")
        return 1
    dt = time.time() - t0
    print(f"\n[连通性测试] 成功  耗时 {dt:.2f}s")
    print(f"  回复：{text[:200]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
