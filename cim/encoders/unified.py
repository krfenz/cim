"""L2 多感官统一编码器：各模态独立编码 -> 共享 token 空间。"""
import torch
import torch.nn as nn

from ..learning.projection import build_projection
from .audio import AudioConv
from .lang import LangEncoder
from .proprio import ProprioMLP
from .vision import SmallViT

MODALITIES = ("vision", "audio", "proprio", "lang")


class MultiSensoryEncoder(nn.Module):
    def __init__(self, cfg, projection_mode="grad"):
        super().__init__()
        d = cfg.token_dim
        self.modalities = MODALITIES
        self.vision = SmallViT(cfg.vision, d)
        self.audio = AudioConv(cfg.audio, d)
        self.proprio = ProprioMLP(cfg.proprio, d)
        self.lang = LangEncoder(cfg.lang, d)
        # 来源嵌入（self/world）：加到语言 token 上，与语义解耦；尺度足够大以便因果门读取
        self.source_emb = nn.Embedding(int(getattr(cfg.lang, "num_roles", 2)), d)
        nn.init.normal_(self.source_emb.weight, std=0.5)
        # 缺失模态的可学习填充 token
        self.mask_token = nn.Parameter(torch.zeros(d))
        nn.init.normal_(self.mask_token, std=0.02)
        self.projections = nn.ModuleDict(
            {m: build_projection(projection_mode, d) for m in MODALITIES}
        )

    def _encode(self, modality, tensor):
        return getattr(self, modality)(tensor)

    def forward(self, inputs, batch=None):
        """inputs: dict[modality] -> tensor 或 None。返回 (tokens (B,M,D), mask (B,M))。

        ``batch`` 显式给出时允许 inputs 全空（全部用 mask token，供纯 idle tick 用）。
        """
        if batch is None:
            for m in MODALITIES:
                t = inputs.get(m)
                if t is not None:
                    batch = t.shape[0]
                    break
        if batch is None:
            raise ValueError("至少需要一个模态输入，或显式给出 batch")

        tokens, mask = [], []
        for m in MODALITIES:
            t = inputs.get(m)
            if t is None:
                tokens.append(self.mask_token.unsqueeze(0).expand(batch, -1))
                mask.append(self.mask_token.new_zeros(batch))
            else:
                tok = self.projections[m](self._encode(m, t))
                if m == "lang":
                    src = inputs.get("lang_src")
                    if src is not None:
                        tok = tok + self.source_emb(src.reshape(-1).long().to(tok.device))
                tokens.append(tok)
                mask.append(self.mask_token.new_ones(batch))
        return torch.stack(tokens, dim=1), torch.stack(mask, dim=1)

    @torch.no_grad()
    def fit(self, inputs) -> int:
        """拟合无梯度投影（CCA 档）；返回被拟合的投影数。"""
        n = 0
        for m in MODALITIES:
            t = inputs.get(m)
            if t is None:
                continue
            fit = getattr(self.projections[m], "fit", None)
            if fit is not None:
                fit(self._encode(m, t))
                n += 1
        return n
