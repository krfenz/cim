"""文本向量化（冻结编码器，不训练）：把对话文本变成 CIM 可吃的语言向量。

- ``hash``: 零依赖字符 n-gram 哈希（离线可用；无语义，先把管线跑通）
- ``bge`` : 本地 bge-small-zh（transformers，冻结；模型缺失时给出清晰提示）

输出维度：hash = 256；bge = 512（须与 CIM 配置 ``encoder.lang.embed_dim`` 一致，
``Mind`` 会自动对齐）。
"""
from __future__ import annotations

import hashlib
import os
from pathlib import Path

import numpy as np

from ..config import ROOT

HASH_DIM = 256
BGE_DIM = 512

#: bge 权重缓存候选目录（都在工作区内，避免写入用户目录，见 AGENTS.md §1）：
#: 依次为 HF_HOME 指定的 hub / CIM 自带缓存 / 工作区共享缓存。
def _bge_cache_candidates() -> list[str]:
    cands = []
    env = os.environ.get("HF_HOME")
    if env:
        cands.append(str(Path(env) / "hub"))
    cands.append(str(ROOT / ".cache" / "hf" / "hub"))
    cands.append(str(ROOT.parent / ".cache" / "hf" / "hub"))
    seen, out = set(), []
    for c in cands:
        if c not in seen:
            seen.add(c)
            out.append(c)
    return out


class TextEmbedder:
    def __init__(self, mode: str = "hash", model_name: str = "BAAI/bge-small-zh-v1.5"):
        self.mode = mode
        self.model_name = model_name
        self._tok = None
        self._model = None
        if mode == "bge":
            self.dim = BGE_DIM
        else:
            self.mode = "hash"
            self.dim = HASH_DIM

    def encode(self, text: str) -> np.ndarray:
        if self.mode == "bge":
            return self._encode_bge(text)
        return self._encode_hash(text)

    # ------------------------------------------------------------------ hash
    def _encode_hash(self, text: str) -> np.ndarray:
        v = np.zeros(self.dim, dtype=np.float32)
        t = (text or "").strip()
        for n in (1, 2, 3):
            for i in range(max(0, len(t) - n + 1)):
                g = t[i:i + n]
                h = int(hashlib.md5(g.encode("utf-8")).hexdigest()[:8], 16)
                v[h % self.dim] += 1.0
        nrm = float(np.linalg.norm(v))
        if nrm > 0:
            v /= nrm
        return v

    # ------------------------------------------------------------------ bge
    def _load_bge(self) -> None:
        if self._model is not None:
            return
        # 缓存一律落在仓库 .cache/；HF_HOME 未设时兜底到仓库自带缓存
        os.environ.setdefault("HF_HOME", str(ROOT / ".cache" / "hf"))
        os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
        from transformers import AutoModel, AutoTokenizer

        last = None
        attempts = [(c, True) for c in _bge_cache_candidates()]      # 先离线读本地缓存
        attempts.append((None, False))                               # 再联网补下
        for cache_dir, offline in attempts:
            kw = {"local_files_only": offline}
            if cache_dir:
                kw["cache_dir"] = cache_dir
            try:
                self._tok = AutoTokenizer.from_pretrained(self.model_name, **kw)
                self._model = AutoModel.from_pretrained(self.model_name, **kw)
                break
            except Exception as e:  # noqa: BLE001
                last = e
                self._tok = self._model = None
        if self._model is None:
            raise RuntimeError(
                f"加载 {self.model_name} 失败：{type(last).__name__}: {last}\n"
                "需要联网下载（HF_ENDPOINT 镜像）或把模型放到本地；"
                "离线时请把 configs/voice.yaml 的 cim.embed 设为 hash。"
            ) from last
        self._model.eval()

    def _encode_bge(self, text: str) -> np.ndarray:
        self._load_bge()
        import torch
        import torch.nn.functional as F

        with torch.no_grad():
            inp = self._tok([text or ""], padding=True, truncation=True,
                            max_length=64, return_tensors="pt")
            out = self._model(**inp)
            v = out.last_hidden_state[:, 0]            # bge 用 CLS 池化
            v = F.normalize(v, dim=-1)
        return v[0].cpu().numpy().astype(np.float32)
