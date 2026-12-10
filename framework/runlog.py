"""拆解过程记录：每次 run 一份目录，事件流 + 每一版组件代码 + 每次 LLM 往返。

为什么单独做一层：实验结论要能回溯到「哪一步、第几版代码、因为什么问题改的」。
只留最终产物的话，没法回答「同一个模型两次拆解差在哪」「修复轮到底改了什么」。

目录布局（root 由调用方给，zoo 用 zoo/runs，patchtst 用 reports/runs）：

  <run_id>/
    manifest.json               环境、模型清单、prompt 布局、起止时间、汇总
    events.jsonl                事件流（一行一个 JSON，追加写，进程崩溃也不丢前面的事件）
    <model>/
      proposal.json             阶段一产出
      components/<组件>/v1.py   第 1 版代码（原样，未格式化）
      components/<组件>/v1.meta.json   这一版怎么来的：attempt、触发原因、checks、weight_map
      final/<组件>.py          本次生效的最终代码快照（generated/ 是覆盖式缓存，会残留旧文件）
      fwm/attempt_1.json        分段表每次尝试的原始回复
      verify.json               端到端数值结果
      report.json               该模型的最终记录
      llm/0001.out.txt          每次 LLM 调用的回复（prompt 默认不存，见 save_prompt）

线程安全：阶段二组件生成与修复是并发的，写事件/写版本都加锁。
"""

from __future__ import annotations

import json
import threading
import time
from datetime import datetime
from pathlib import Path

from .llm import MockClient


class RunRecorder:
    def __init__(self, root, run_id: str | None = None, manifest: dict | None = None):
        self.root = Path(root)
        self.run_id = run_id or datetime.now().strftime("%Y%m%d-%H%M%S")
        self.dir = self.root / self.run_id
        self.dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._seq = 0
        self._versions: dict[tuple[str, str], int] = {}
        self.manifest = dict(manifest or {})
        self.manifest.setdefault("run_id", self.run_id)
        self.manifest.setdefault("started", datetime.now().isoformat(timespec="seconds"))
        self.write_manifest()
        (self.root / "LATEST.txt").write_text(self.run_id, encoding="utf-8")

    # ---------------------------------------------------------------- 基础
    def _append(self, path: Path, text: str) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with self._lock:
            with path.open("a", encoding="utf-8") as f:
                f.write(text if text.endswith("\n") else text + "\n")

    def event(self, action: str, **fields) -> int:
        """记录一个过程事件。返回事件序号，便于在报告里互相引用。"""
        with self._lock:
            self._seq += 1
            seq = self._seq
        rec = {"seq": seq, "t": datetime.now().strftime("%H:%M:%S"), "ts": round(time.time(), 3),
               "action": action}
        rec.update(fields)
        self._append(self.dir / "events.jsonl", json.dumps(rec, ensure_ascii=False, default=str))
        return seq

    def next_seq(self) -> int:
        with self._lock:
            self._seq += 1
            return self._seq

    def next_version(self, model: str, component: str) -> int:
        """组件代码版本号：v1 = 首次生成，v2 = 第 1 次修复，依此类推。"""
        with self._lock:
            key = (model, component)
            self._versions[key] = self._versions.get(key, 0) + 1
            return self._versions[key]

    def versions(self) -> dict:
        return {f"{m}/{c}": v for (m, c), v in sorted(self._versions.items())}

    # ---------------------------------------------------------------- 产物
    def save_text(self, rel: str, text: str) -> Path:
        path = self.dir / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        return path

    def save_json(self, rel: str, obj) -> Path:
        return self.save_text(rel, json.dumps(obj, ensure_ascii=False, indent=2, default=str))

    def save_code(self, model: str, component: str, version: int, code: str,
                  meta: dict | None = None) -> Path:
        rel = Path(model) / "components" / component
        path = self.save_text(str(rel / f"v{version}.py"), code)
        self.save_json(str(rel / f"v{version}.meta.json"), dict(meta or {}, version=version))
        return path

    def write_manifest(self, **extra) -> None:
        self.manifest.update(extra)
        self.save_json("manifest.json", self.manifest)

    def close(self) -> None:
        self.write_manifest(finished=datetime.now().isoformat(timespec="seconds"),
                            events=self._seq, versions=self.versions(),
                            total_seconds=round(time.time() - self._t0, 1)
                            if hasattr(self, "_t0") else None)

    def __enter__(self):
        self._t0 = time.time()
        return self

    def __exit__(self, *exc):
        self.close()
        return False


class RecordingLLM:
    """包一层 LLMClient：每次往返都记进事件流（耗时、体积、哈希），回复落盘。

    prompt 默认只记哈希与长度（单次 50KB+，存下来会让 run 目录膨胀十倍），
    需要逐字复现时加 save_prompt=True —— 那是重放用的，不是日常对比用的。
    """

    def __init__(self, client, recorder: RunRecorder, ctx: dict | None = None,
                 save_prompt: bool = False):
        self.client = client
        self.recorder = recorder
        self.ctx = dict(ctx or {})
        self.save_prompt = save_prompt
        self.is_mock = isinstance(client, MockClient)
        version = getattr(getattr(client, "config", None), "model", None)
        self.model_name = version

    def complete(self, system: str, user: str, temperature: float = None) -> str:
        seq = self.recorder.next_seq()
        t0 = time.time()
        try:
            text = self.client.complete(system, user, temperature=temperature)
        except Exception as e:  # noqa: BLE001
            self.recorder.event(
                "llm.call", status="error", seq_ref=seq, seconds=round(time.time() - t0, 2),
                prompt_chars=len(system) + len(user), error=f"{type(e).__name__}: {e}",
                **self.ctx)
            raise
        import hashlib
        digest = hashlib.sha1((system + "\x00" + user).encode("utf-8")).hexdigest()[:12]
        usage = dict(getattr(self.client, "usage_totals", {}) or {})
        self.recorder.event(
            "llm.call", status="ok", seq_ref=seq, temperature=temperature,
            seconds=round(time.time() - t0, 2), prompt_chars=len(system) + len(user),
            response_chars=len(text), prompt_sha=digest, calls=usage.get("calls"),
            input_tokens=usage.get("prompt_tokens"),
            cache_hit=usage.get("cache_hit_tokens"), **self.ctx)
        # 落在模型子目录下：run 根目录只放 manifest/events，一级目录必须都是「模型」
        sub = self.ctx.get("model_key") or "llm"
        if self.save_prompt:
            self.recorder.save_json(f"{sub}/llm/{seq:04d}.json",
                                    {"system": system, "user": user,
                                     "temperature": temperature, "response": text})
        else:
            self.recorder.save_text(f"{sub}/llm/{seq:04d}.out.txt", text)
        return text

    # ---- 透传给上层（stage2 判断是否并发、取用量） ----
    @property
    def usage_totals(self) -> dict:
        return dict(getattr(self.client, "usage_totals", {}) or {})

    def usage_summary(self) -> str:
        return getattr(self.client, "usage_summary", lambda: "[]")()

    def __getattr__(self, item):
        return getattr(self.client, item)
