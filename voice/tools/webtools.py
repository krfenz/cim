"""只读上网工具：网页抓取 → 纯文本；搜索（DuckDuckGo / Bing / 百度）。

零新依赖：只用 ``requests`` + 正则做 HTML→文本（不引 bs4/lxml）。
"""
from __future__ import annotations

import html
import re
from urllib.parse import parse_qs, unquote, urlparse

import requests

UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) CIM/0.1"}


def html_to_text(h: str) -> str:
    """粗糙但够用的 HTML → 纯文本。"""
    h = re.sub(r"(?is)<(script|style|noscript|svg|head)[^>]*>.*?</\1>", " ", h)
    h = re.sub(r"(?is)<br\s*/?>", "\n", h)
    h = re.sub(r"(?is)</(p|div|li|h[1-6]|tr|article|section)>", "\n", h)
    h = re.sub(r"(?s)<[^>]+>", " ", h)
    h = html.unescape(h)
    h = re.sub(r"[ \t\r\f\v\u00a0]+", " ", h)
    h = re.sub(r"\n\s*\n+", "\n", h)
    return h.strip()


def _clean_title(s: str) -> str:
    return html_to_text(s)[:200]


def _ddg(query: str, n: int, timeout: float) -> list[dict]:
    r = requests.get("https://html.duckduckgo.com/html/", params={"q": query},
                     headers=UA, timeout=timeout)
    r.raise_for_status()
    out = []
    for m in re.finditer(r'<a[^>]+class="result__a"[^>]+href="([^"]+)"[^>]*>(.*?)</a>',
                         r.text, re.S):
        href, title = m.group(1), _clean_title(m.group(2))
        if "uddg=" in href:
            qs = parse_qs(urlparse(href).query)
            href = unquote(qs.get("uddg", [href])[0])
        out.append({"title": title, "url": href})
        if len(out) >= n:
            break
    snips = re.findall(r'class="result__snippet"[^>]*>(.*?)</a>', r.text, re.S)
    for i, s in enumerate(snips[:len(out)]):
        out[i]["snippet"] = _clean_title(s)
    return out


def _bing(query: str, n: int, timeout: float) -> list[dict]:
    r = requests.get("https://www.bing.com/search", params={"q": query},
                     headers=UA, timeout=timeout)
    r.raise_for_status()
    out = []
    for m in re.finditer(r'<li class="b_algo".*?<h2>\s*<a[^>]+href="([^"]+)"[^>]*>(.*?)</a>',
                         r.text, re.S):
        out.append({"title": _clean_title(m.group(2)), "url": m.group(1)})
        if len(out) >= n:
            break
    return out


def _baidu(query: str, n: int, timeout: float) -> list[dict]:
    r = requests.get("https://www.baidu.com/s", params={"wd": query},
                     headers=UA, timeout=timeout)
    r.raise_for_status()
    return _h3_links(r.text, n)


def _h3_links(t: str, n: int) -> list[dict]:
    """通用：<h3 ...><a href="...">title</a>（搜狗/360 等中文搜索可用）。"""
    out = []
    for m in re.finditer(r'<h3[^>]*>\s*<a[^>]*href="([^"]+)"[^>]*>(.*?)</a>', t, re.S):
        href = m.group(1)
        if not href.startswith("http"):
            continue
        out.append({"title": _clean_title(m.group(2)), "url": href})
        if len(out) >= n:
            break
    return out


def _sogou(query: str, n: int, timeout: float) -> list[dict]:
    r = requests.get("https://www.sogou.com/web", params={"query": query},
                     headers=UA, timeout=timeout)
    r.raise_for_status()
    return _h3_links(r.text, n)


def _so360(query: str, n: int, timeout: float) -> list[dict]:
    r = requests.get("https://www.so.com/s", params={"q": query},
                     headers=UA, timeout=timeout)
    r.raise_for_status()
    return _h3_links(r.text, n)


_BACKENDS = {"sogou": _sogou, "360": _so360, "bing": _bing, "baidu": _baidu,
             "duckduckgo": _ddg}


def search(query: str, backend: str, n: int, timeout: float) -> list[dict]:
    """按顺序尝试后端，返回第一个有结果的后端（本网络下 Bing/DDG/维基多不通）。"""
    order = [backend, "sogou", "360", "bing", "baidu", "duckduckgo"]
    seen: set = set()
    last_err = None
    for b in order:
        b = (b or "").lower()
        if b in seen or b not in _BACKENDS:
            continue
        seen.add(b)
        try:
            res = _BACKENDS[b](query, n, timeout)
            if res:
                return res
        except Exception as e:  # noqa: BLE001
            last_err = e
    if last_err is not None:
        raise last_err
    return []


def make_web_tools(cfg, gate):
    """返回 (web_fetch, web_search) 两个可注册函数。"""

    def web_fetch(args: dict) -> dict:
        url = str(args.get("url", "")).strip()
        ok, why = gate.check_domain(url)
        if not ok:
            return {"error": why}
        r = requests.get(url, headers=UA, timeout=float(cfg.web.timeout))
        r.raise_for_status()
        ok2, why2 = gate.check_domain(r.url)          # 堵住重定向绕过白名单
        if not ok2:
            return {"error": f"重定向到非白名单域名：{why2}"}
        text = html_to_text(r.text)
        limit = int(cfg.web.max_kb) * 1024
        if len(text) > limit:
            text = text[:limit] + "\n...(已截断)"
        return {"url": url, "status": r.status_code, "text": text}

    def web_search(args: dict) -> dict:
        q = str(args.get("query", "")).strip()
        if not q:
            return {"error": "缺少 query"}
        n = max(1, min(10, int(args.get("max_results", 5) or 5)))
        backend = str(args.get("backend") or cfg.web.search_backend)
        return {"query": q, "backend": backend,
                "results": search(q, backend, n, float(cfg.web.timeout))}

    return web_fetch, web_search
