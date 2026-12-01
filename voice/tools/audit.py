"""工具调用审计：每次调用落 ``runs/tools.jsonl``（便于回溯 / 调试 / 风控）。"""
from __future__ import annotations

import json
import time
from pathlib import Path

from ..config import ROOT


class Audit:
    def __init__(self, path: str | Path | None = None):
        self.path = Path(path) if path else (ROOT / "runs" / "tools.jsonl")

    def log(self, record: dict) -> None:
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            rec = dict(record)
            rec.setdefault("ts", time.time())
            with self.path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        except Exception:  # noqa: BLE001
            pass
