"""工具注册表 + 统一调用：权限门 → 审批 → 干跑 → 执行 → 审计。"""
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Callable


@dataclass
class ToolSpec:
    name: str
    level: str          # read | write | interact
    description: str
    params: dict        # JSON Schema
    func: Callable[[dict], dict]


def _summary(result, limit: int = 600) -> str:
    try:
        s = json.dumps(result, ensure_ascii=False)
    except Exception:  # noqa: BLE001
        s = str(result)
    return s[:limit]


class ToolRegistry:
    def __init__(self, cfg, gate, audit):
        self.cfg = cfg
        self.gate = gate
        self.audit = audit
        self._tools: dict[str, ToolSpec] = {}

    def register(self, spec: ToolSpec) -> None:
        self._tools[spec.name] = spec

    def specs(self) -> list[dict]:
        """OpenAI function-calling 格式的工具声明。"""
        return [{"type": "function",
                 "function": {"name": s.name, "description": s.description,
                              "parameters": s.params}}
                for s in self._tools.values()]

    def call(self, name: str, args: dict) -> dict:
        spec = self._tools.get(name)
        if spec is None:
            return {"ok": False, "error": f"未知工具：{name}"}
        if not self.gate.rate_ok():
            self.audit.log({"tool": name, "args": args, "ok": False, "blocked": "rate"})
            return {"ok": False, "error": "触发限速，请稍后再试"}
        if not self.gate.approve(spec.level, name, args):
            self.audit.log({"tool": name, "args": args, "ok": False, "blocked": "approval"})
            return {"ok": False, "error": "未获批准（权限门拒绝）"}
        if self.cfg.dry_run:
            self.gate.note_call()
            self.audit.log({"tool": name, "args": args, "ok": True, "dry_run": True})
            return {"ok": True, "dry_run": True, "result": "(dry-run 未真正执行)"}
        try:
            result = spec.func(args or {})
            ok = not (isinstance(result, dict) and result.get("error"))
            self.gate.note_call()
            self.audit.log({"tool": name, "args": args, "ok": ok, "result": _summary(result)})
            return {"ok": ok, "result": result}
        except Exception as e:  # noqa: BLE001
            self.audit.log({"tool": name, "args": args, "ok": False,
                            "error": f"{type(e).__name__}: {e}"})
            return {"ok": False, "error": f"{type(e).__name__}: {e}"}
