"""voice.tools —— 给 CIM 的 Agency 层（工具注册 + 权限门 + 审计）。

T1 提供只读上网工具（web_fetch / web_search）；B站/Obsidian/豆包后续阶段加入。
"""
from __future__ import annotations

from .audit import Audit
from .permissions import PermissionGate
from .registry import ToolRegistry, ToolSpec
from .webtools import html_to_text, make_web_tools

__all__ = ["Audit", "PermissionGate", "ToolRegistry", "ToolSpec",
           "build_registry", "html_to_text"]


def build_registry(cfg, gate, audit, extra_tools=None) -> ToolRegistry:
    """按配置组装工具注册表（只读上网 + 可选额外工具如 commonsense）。"""
    reg = ToolRegistry(cfg, gate, audit)
    fetch, search = make_web_tools(cfg, gate)

    reg.register(ToolSpec(
        "web_fetch", "read", "抓取一个网页并返回纯文本正文（受域名白名单限制）。",
        {"type": "object",
         "properties": {"url": {"type": "string", "description": "完整 URL"}},
         "required": ["url"]}, fetch))
    reg.register(ToolSpec(
        "web_search", "read", "用搜索引擎搜索关键词，返回若干条 标题/链接/摘要。",
        {"type": "object",
         "properties": {"query": {"type": "string"},
                        "max_results": {"type": "integer", "description": "默认 5"}},
         "required": ["query"]}, search))
    for spec in (extra_tools or []):
        reg.register(spec)
    return reg
