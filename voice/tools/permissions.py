"""工具权限门：档位 + 域名白名单 + 路径沙箱（含工作区外显式白名单）+ 限速 + 审批。

设计原则（对齐 AGENTS.md §1）：
- 本地文件默认只允许在**仓库工作区**内读写；
- 工作区之外的路径只放行 ``c_drive_exceptions`` 里显式列出的白名单；
- ``read`` 自动放行，``write``/``interact`` 默认需要人工审批。
"""
from __future__ import annotations

import time
from collections import deque
from pathlib import Path
from urllib.parse import urlparse

from ..config import ROOT

WORKSPACE = ROOT.parent          # 工作区 = 仓库根的上一级


def _norm(p) -> Path:
    try:
        return Path(p).expanduser().resolve()
    except Exception:  # noqa: BLE001
        return Path(p)


class PermissionGate:
    def __init__(self, cfg, on_approve=None):
        self.cfg = cfg
        self.on_approve = on_approve          # callback(name, level, args) -> bool
        self._calls: deque = deque()
        self.approvals = 0
        self.denials = 0

    # ------------------------------------------------------------------ 档位
    def _levels(self) -> set:
        return {s.strip() for s in str(self.cfg.approval).split(",") if s.strip()}

    def needs_approval(self, level: str) -> bool:
        return level in self._levels()

    # ------------------------------------------------------------------ 限速
    def rate_ok(self) -> bool:
        now = time.time()
        while self._calls and now - self._calls[0] > 60.0:
            self._calls.popleft()
        return len(self._calls) < int(self.cfg.rate_limit_per_min)

    def note_call(self) -> None:
        self._calls.append(time.time())

    # ------------------------------------------------------------------ 域名
    def check_domain(self, url: str):
        host = (urlparse(url).hostname or "").lower()
        if not host:
            return False, "无效 URL"
        for d in self.cfg.web.allow_domains:
            d = str(d).lower().lstrip(".")
            if host == d or host.endswith("." + d):
                return True, ""
        return False, f"域名不在白名单：{host}"

    # ------------------------------------------------------------------ 路径沙箱
    def check_path(self, path, write: bool = False):
        p = _norm(path)
        allowed = [_norm(WORKSPACE)] + [_norm(x) for x in self.cfg.c_drive_exceptions]
        for base in allowed:
            try:
                p.relative_to(base)
                return True, ""
            except ValueError:
                continue
        return False, f"路径不在允许范围（工作区或显式白名单）：{p}"

    # ------------------------------------------------------------------ 审批
    def approve(self, level: str, name: str, args: dict) -> bool:
        if not self.needs_approval(level):
            return True
        if self.on_approve is None:
            self.denials += 1
            return False
        ok = bool(self.on_approve(name, level, args))
        if ok:
            self.approvals += 1
        else:
            self.denials += 1
        return ok
