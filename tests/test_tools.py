"""工具层单测：HTML 提取 / 权限门（域名·路径沙箱·审批）/ 干跑。"""
import os
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

#: 模拟「工作区之外的显式白名单目录」（临时目录，不依赖任何本机路径）
APPROVED_DIR = os.path.join(tempfile.gettempdir(), "cim-approved")

#: 一个既不在工作区、也不在白名单里的路径（跨平台：Windows 落在用户目录，POSIX 落在 /）
OUTSIDE_DIR = os.path.join(os.path.dirname(tempfile.gettempdir()), "cim-outside-test")


def _cfg():
    from voice.config import ToolsConfig

    return ToolsConfig(enable=True, dry_run=True, approval="write,interact",
                       c_drive_exceptions=[APPROVED_DIR])


def test_html_to_text():
    from voice.tools.webtools import html_to_text

    h = "<html><head><style>x{}</style></head><body><h1>标题</h1><script>bad()</script>" \
        "<p>正文 &amp; 内容</p></body></html>"
    t = html_to_text(h)
    assert "标题" in t and "正文 & 内容" in t
    assert "bad()" not in t and "x{}" not in t and "<p>" not in t


def test_permission_domain():
    from voice.tools.permissions import PermissionGate

    g = PermissionGate(_cfg())
    assert g.check_domain("https://www.bilibili.com/video/BV1")[0]
    assert g.check_domain("https://api.bilibili.com/x")[0]
    assert not g.check_domain("https://evil.example.com")[0]
    assert not g.check_domain("not a url")[0]


def test_permission_path_sandbox():
    from voice.tools.permissions import WORKSPACE, PermissionGate

    g = PermissionGate(_cfg())
    assert g.check_path(WORKSPACE / "runs" / "a.md", write=True)[0]
    assert g.check_path(os.path.join(APPROVED_DIR, "n.md"), write=True)[0]
    assert not g.check_path(os.path.join(OUTSIDE_DIR, "x.txt"), write=True)[0]
    # 目录穿越应被拒绝（解析后落在白名单外）
    assert not g.check_path(os.path.join(APPROVED_DIR, "..", "..", "secret.md"))[0]


def test_registry_dry_run_and_unknown():
    from voice.tools import Audit, PermissionGate, build_registry

    cfg = _cfg()
    reg = build_registry(cfg, PermissionGate(cfg), Audit(os.path.join(ROOT, "runs", "_t.jsonl")))
    names = {s["function"]["name"] for s in reg.specs()}
    assert {"web_fetch", "web_search"} <= names
    r = reg.call("web_search", {"query": "测试"})
    assert r["ok"] and r.get("dry_run")
    assert not reg.call("no_such_tool", {})["ok"]


def test_registry_write_requires_approval():
    from voice.tools import Audit, PermissionGate, ToolRegistry, ToolSpec

    cfg = _cfg()
    cfg.dry_run = False
    gate = PermissionGate(cfg, on_approve=None)      # 无审批回调 -> 拒绝
    reg = ToolRegistry(cfg, gate, Audit(os.path.join(ROOT, "runs", "_t.jsonl")))
    reg.register(ToolSpec("danger", "write", "写文件", {"type": "object"}, lambda a: {"ok": 1}))
    r = reg.call("danger", {})
    assert not r["ok"] and "批准" in r["error"]


def test_parse_tool_call():
    from voice.app.loop import _parse_tool_call

    assert _parse_tool_call('{"tool":"web_search","args":{"query":"x"}}') == \
        ("web_search", {"query": "x"})
    assert _parse_tool_call('```json\n{"tool": "web_fetch", "args": {"url": "https://a"}}\n```')[0] \
        == "web_fetch"
    # 宽松兜底：小模型把键名写歪（多冒号/空格）
    name, args = _parse_tool_call('{"tool": "web_search", "args": {"query: ": "人工智能"}}')
    assert name == "web_search" and args.get("query") == "人工智能"
    assert _parse_tool_call("普通回答，没有工具调用") is None

