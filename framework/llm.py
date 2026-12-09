"""LLM 客户端抽象 + JSON 提取 + 重试 + Mock（离线测试）。

默认走 Anthropic Messages API 兼容端点（本环境是 DeepSeek 的 /anthropic），
用环境变量 ANTHROPIC_BASE_URL / ANTHROPIC_AUTH_TOKEN 配置；也可注入 MockClient 离线跑。

零第三方依赖：只用标准库 urllib 发 POST，任何 Anthropic 兼容端点（含 DeepSeek/vLLM/Ollama）
都能用，无需安装 openai/httpx。
"""

from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request
from pathlib import Path


def _claude_settings_env() -> dict:
    """读取 ~/.claude/settings.json 的 env 块（Claude Code 存的凭证/模型配置）。

    这样在交互 shell 里没 export ANTHROPIC_AUTH_TOKEN 时，也能直接从配置文件读到。
    读取失败（文件不存在/格式不对）静默返回空 dict。
    """
    path = Path.home() / ".claude" / "settings.json"
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        env = data.get("env", {})
        return env if isinstance(env, dict) else {}
    except Exception:  # noqa: BLE001
        return {}


class LLMClient:
    """Anthropic Messages API 兼容客户端。

    配置读取优先级（api_key/base_url/model 依次）：
      1. 显式参数
      2. 环境变量（ANTHROPIC_AUTH_TOKEN / ANTHROPIC_BASE_URL / ANTHROPIC_DEFAULT_SONNET_MODEL）
      3. ~/.claude/settings.json 的 env 块
      4. 内置默认值
    """

    def __init__(self, base_url: str = None, api_key: str = None, model: str = None,
                 max_tokens: int = 8000, temperature: float = 0.0,
                 thinking_budget: int = None):
        claude_env = _claude_settings_env()
        self.base_url = (base_url or os.environ.get("ANTHROPIC_BASE_URL")
                         or claude_env.get("ANTHROPIC_BASE_URL")
                         or "https://api.deepseek.com/anthropic").rstrip("/")
        self.api_key = (api_key or os.environ.get("ANTHROPIC_AUTH_TOKEN")
                        or claude_env.get("ANTHROPIC_AUTH_TOKEN", ""))
        self.model = (model or os.environ.get("ANTHROPIC_DEFAULT_SONNET_MODEL")
                      or claude_env.get("ANTHROPIC_DEFAULT_SONNET_MODEL")
                      or "deepseek-v4-pro")
        self.max_tokens = max_tokens
        self.temperature = temperature
        # thinking 预算（token 数）：限制思考占用，把额度留给正文。None=不限制。
        self.thinking_budget = thinking_budget

    def complete(self, system: str, user: str) -> str:
        """发一次对话，返回 assistant 的正文（只拼接 type=="text" 的块，忽略 thinking）。"""
        if not self.api_key:
            raise RuntimeError(
                "未设置 API key：请 export ANTHROPIC_AUTH_TOKEN=<你的token>，"
                "或传 --api-key。当前从环境变量 ANTHROPIC_AUTH_TOKEN 读到的 key 为空。"
            )
        url = self.base_url + "/v1/messages"
        payload = {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
            "system": system,
            "messages": [{"role": "user", "content": user}],
        }
        if self.thinking_budget is not None:
            # 限制 thinking 预算，避免思考吃满 max_tokens 导致正文为空
            payload["thinking"] = {"type": "enabled", "budget_tokens": self.thinking_budget}
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "x-api-key": self.api_key,
                "anthropic-version": "2023-06-01",
                "content-type": "application/json",
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=600) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            raise RuntimeError(f"LLM 请求失败 HTTP {e.code}: {e.read().decode()[:500]}") from e

        texts = [b.get("text", "") for b in data.get("content", []) if b.get("type") == "text"]
        text = "".join(texts).strip()
        if not text:
            raise RuntimeError("LLM 回复中没有 text 块（可能被 thinking 占满 max_tokens）")
        return text


class MockClient(LLMClient):
    """离线测试用：按顺序回放预先写好的回复，不真正联网。"""

    def __init__(self, responses: list[str]):
        super().__init__(base_url="mock", api_key="", model="mock")
        self.responses = responses
        self.idx = 0
        self.calls: list[dict] = []

    def complete(self, system: str, user: str) -> str:
        self.calls.append({"system": system, "user": user})
        r = self.responses[self.idx % len(self.responses)]
        self.idx += 1
        return r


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
