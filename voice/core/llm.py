"""LLM 客户端 + 本地 Qwen 服务进程管理。

- ``LLMClient``：OpenAI 兼容 /chat/completions（无人格/记忆逻辑，由 ``loop`` 拼 prompt）；
  另提供 ``configured/connected`` 区分“已配置”与“真的连上了”。
- ``LocalQwenServer``：用 llama.cpp 起/停本地 Qwen 子进程，供总控 GUI 一键启停。
"""
from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path
from urllib.parse import urlparse

import requests

from ..config import ROOT, LLMConfig

#: 默认本地 Qwen GGUF
DEFAULT_MODEL = ROOT / "models" / "qwen2.5-3b-instruct-q4_k_m.gguf"


class LLMClient:
    def __init__(self, cfg: LLMConfig):
        self.cfg = cfg

    # ------------------------------------------------------------------ 可用性
    def configured(self) -> bool:
        """只看配置：enable + api_key 非空。"""
        return bool(self.cfg.enable and self.cfg.api_key)

    def available(self) -> bool:
        """兼容旧语义：是否已配置。"""
        return self.configured()

    def ping(self, timeout: float = 1.0) -> bool:
        """轻量连通性探测：GET /models。"""
        try:
            url = self.cfg.base_url.rstrip("/") + "/models"
            return requests.get(url, timeout=timeout).status_code == 200
        except Exception:  # noqa: BLE001
            return False

    def connected(self) -> bool:
        return self.configured() and self.ping()

    def status_text(self) -> str:
        if not self.configured():
            return "未配置"
        return "已连接" if self.ping() else "未连接"

    # ------------------------------------------------------------------ 对话
    def chat(self, messages: list[dict], temperature: float | None = None,
             max_tokens: int | None = None) -> str:
        return self.chat_raw(messages, temperature=temperature,
                             max_tokens=max_tokens).get("content") or ""

    def chat_raw(self, messages: list[dict], tools: list | None = None,
                 tool_choice: str = "auto", temperature: float | None = None,
                 max_tokens: int | None = None) -> dict:
        """返回 {"content": str, "tool_calls": list|None}；tools 走 function-calling。"""
        if not self.configured():
            return {"content": self.cfg.fallback_reply, "tool_calls": None}
        url = self.cfg.base_url.rstrip("/") + "/chat/completions"
        payload = {"model": self.cfg.model, "messages": messages,
                   "temperature": self.cfg.temperature if temperature is None else temperature,
                   "max_tokens": self.cfg.max_tokens if max_tokens is None else max_tokens,
                   "stream": False}
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = tool_choice
        try:
            resp = requests.post(
                url,
                headers={"Authorization": f"Bearer {self.cfg.api_key}",
                         "Content-Type": "application/json"},
                json=payload, timeout=self.cfg.timeout,
            )
            resp.raise_for_status()
            msg = resp.json()["choices"][0]["message"]
            return {"content": (msg.get("content") or "").strip(),
                    "tool_calls": msg.get("tool_calls")}
        except Exception as e:  # noqa: BLE001
            return {"content": f"{self.cfg.fallback_reply}（{type(e).__name__}）",
                    "tool_calls": None, "error": str(e)}


class LocalQwenServer:
    """本地 Qwen 服务进程（llama.cpp OpenAI 兼容）的启停与状态。"""

    def __init__(self, cfg: LLMConfig):
        self.cfg = cfg
        parsed = urlparse(cfg.base_url)
        self.host = parsed.hostname or "127.0.0.1"
        self.port = parsed.port or 8000
        self.model_path = Path(cfg.server_model) if cfg.server_model else DEFAULT_MODEL
        self._proc: subprocess.Popen | None = None
        self._owned = False          # 是否由本对象启动（避免误杀外部进程）
        self._last_error = ""

    # ------------------------------------------------------------------ 状态
    def _ping(self, timeout: float = 0.5) -> bool:
        try:
            url = self.cfg.base_url.rstrip("/") + "/models"
            return requests.get(url, timeout=timeout).status_code == 200
        except Exception:  # noqa: BLE001
            return False

    @property
    def running(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    def status_text(self) -> str:
        if self._ping():
            return "已连接" if self.running else "已连接(外部)"
        if self.running:
            return "启动中"
        if self._last_error:
            return f"错误：{self._last_error}"
        return "未启动"

    # ------------------------------------------------------------------ 启停
    def start(self, wait: bool = True, timeout: float = 240.0) -> bool:
        """启动子进程；wait=True 时轮询到就绪（供后台线程调用）。"""
        if self._ping():
            return True                       # 已有服务（外部或已起）
        if not self.model_path.exists():
            self._last_error = f"模型不存在：{self.model_path}"
            return False
        cmd = [sys.executable, "-m", "llama_cpp.server",
               "--model", str(self.model_path), "--host", self.host, "--port", str(self.port),
               "--n_ctx", str(int(self.cfg.n_ctx)),
               "--n_gpu_layers", str(int(self.cfg.n_gpu_layers)),
               "--chat_format", "chatml"]
        try:
            self._proc = subprocess.Popen(cmd, cwd=str(ROOT))
            self._owned = True
            self._last_error = ""
        except Exception as e:  # noqa: BLE001
            self._last_error = f"{type(e).__name__}: {e}"
            self._proc = None
            return False
        if not wait:
            return True
        deadline = time.time() + timeout
        while time.time() < deadline:
            if self._ping():
                return True
            if self._proc.poll() is not None:      # 进程退出
                self._last_error = f"进程退出(code={self._proc.returncode})"
                self._proc = None
                return False
            time.sleep(0.5)
        self._last_error = "启动超时"
        return False

    def stop(self) -> None:
        """只终止由本对象启动的进程。"""
        if self._proc is None:
            return
        if self._owned:
            try:
                self._proc.terminate()
                try:
                    self._proc.wait(timeout=5.0)
                except Exception:  # noqa: BLE001
                    self._proc.kill()
            except Exception:  # noqa: BLE001
                pass
        self._proc = None
        self._owned = False
