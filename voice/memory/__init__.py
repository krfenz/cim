"""voice.memory —— 对话记忆库（文本 ↔ 向量），供 CIM 检索式「想起」内容。"""
from __future__ import annotations

from .store import MemoryStore

__all__ = ["MemoryStore"]
