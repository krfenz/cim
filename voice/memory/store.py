"""对话记忆库：文本 ↔ 向量，供 CIM「想起」内容（检索式口）。

- 每条记录存：文本、bge 向量(512)、CIM 内容向量(256)、来源 role、时间。
- 检索：numpy 余弦 top-k（不引 faiss）；可指定空间 ``cim`` 或 ``bge``。
- 落盘：JSONL（``.cache/voice/memory.jsonl``），启动自动加载、可续写。
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from ..config import ROOT


def _norm(v) -> np.ndarray | None:
    if v is None:
        return None
    a = np.asarray(v, dtype=np.float32).reshape(-1)
    n = float(np.linalg.norm(a))
    return a / n if n > 1e-8 else a


class MemoryStore:
    def __init__(self, path: str | Path | None = None, max_records: int = 2000):
        p = Path(path) if path else (ROOT / ".cache" / "voice" / "memory.jsonl")
        if not p.is_absolute():
            p = ROOT / p
        self.path = p
        self.max_records = int(max_records)
        self.texts: list[str] = []
        self.roles: list[str] = []
        self.ts: list[float] = []
        self.bge: list[np.ndarray | None] = []
        self.cim: list[np.ndarray | None] = []
        self._load()

    # ------------------------------------------------------------------ 增
    def add(self, text: str, bge=None, cim=None, role: str = "world") -> None:
        text = (text or "").strip()
        if not text:
            return
        self.texts.append(text)
        self.roles.append(role)
        self.ts.append(time.time())
        self.bge.append(_norm(bge))
        self.cim.append(_norm(cim))
        if len(self.texts) > self.max_records:
            self._trim()
        self.save()

    def _trim(self) -> None:
        k = len(self.texts) - self.max_records
        for arr in (self.texts, self.roles, self.ts, self.bge, self.cim):
            del arr[:k]

    # ------------------------------------------------------------------ 检索
    def search(self, query, k: int = 3, space: str = "cim") -> list[dict]:
        q = _norm(query)
        if q is None or not self.texts:
            return []
        store = self.cim if space == "cim" else self.bge
        idx = [i for i, v in enumerate(store) if v is not None and v.shape == q.shape]
        if not idx:
            return []
        mat = np.stack([store[i] for i in idx])          # (N, D)
        sims = mat @ q
        order = np.argsort(-sims)[:max(1, k)]
        out = []
        for j in order:
            i = idx[int(j)]
            out.append({"text": self.texts[i], "role": self.roles[i],
                        "score": round(float(sims[int(j)]), 4)})
        return out

    # ------------------------------------------------------------------ 持久化
    def save(self) -> None:
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("w", encoding="utf-8") as f:
                for i in range(len(self.texts)):
                    rec = {"text": self.texts[i], "role": self.roles[i], "ts": self.ts[i],
                           "bge": None if self.bge[i] is None else self.bge[i].tolist(),
                           "cim": None if self.cim[i] is None else self.cim[i].tolist()}
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        except Exception:  # noqa: BLE001
            pass

    def _load(self) -> None:
        if not self.path.exists():
            return
        try:
            with self.path.open("r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    r = json.loads(line)
                    self.texts.append(r.get("text", ""))
                    self.roles.append(r.get("role", "world"))
                    self.ts.append(float(r.get("ts", 0.0)))
                    self.bge.append(None if r.get("bge") is None
                                    else np.asarray(r["bge"], dtype=np.float32))
                    self.cim.append(None if r.get("cim") is None
                                    else np.asarray(r["cim"], dtype=np.float32))
        except Exception:  # noqa: BLE001
            pass

    def clear(self) -> None:
        for arr in (self.texts, self.roles, self.ts, self.bge, self.cim):
            arr.clear()
        self.save()

    def __len__(self) -> int:
        return len(self.texts)
