"""CCA / 线性解：无梯度的投影与对齐（M2）。

- ``whitening(X)``      闭式 ZCA 白化矩阵（SVD），使 ``cov(X @ W) ≈ I``。
- ``CCAProjection``     无梯度线性投影，权重是 buffer，由 :meth:`fit` 拟合。
- ``cca_stat``          跨模态相关统计（detach，仅作监控 / 对齐目标）。

这些机制**不参与反向传播**，用来替换 L2 投影层与对齐损失。
"""
from __future__ import annotations

import torch
import torch.nn as nn


def _center(x: torch.Tensor) -> torch.Tensor:
    return x - x.mean(dim=0, keepdim=True)


def whitening(x: torch.Tensor, eps: float = 1e-5, shrink: float = 0.1) -> torch.Tensor:
    """ZCA 白化矩阵 W (D,D)：``cov(x @ W) ≈ I``。输入 x: (N,D)。无梯度。

    加对角收缩（``shrink``）并给特征值设下限，避免小样本 / 病态协方差把噪声放大。
    """
    x = _center(x.double())
    n = max(1, x.shape[0] - 1)
    cov = (x.t() @ x) / n
    d = cov.shape[0]
    eye = torch.eye(d, dtype=cov.dtype, device=cov.device)
    tr = cov.diagonal().mean().clamp(min=eps)
    cov = cov + (shrink * tr) * eye
    evals, evecs = torch.linalg.eigh(cov)          # 对称矩阵，稳定
    evals = evals.clamp(min=tr * 1e-3)
    w = evecs @ torch.diag(evals.rsqrt()) @ evecs.t()
    return w.to(torch.float32)


class CCAProjection(nn.Module):
    """无梯度线性投影：``weight`` 为 buffer，由 :meth:`fit` 用白化解更新。"""

    def __init__(self, dim: int):
        super().__init__()
        self.register_buffer("weight", torch.eye(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x @ self.weight

    @torch.no_grad()
    def fit(self, features: torch.Tensor) -> None:
        """用一批特征 (N,D) 拟合白化投影；并做尺度对齐（输出范数 ≈ 输入范数）。"""
        if features.ndim != 2 or features.shape[0] < 2:
            return
        f = features.detach().float()
        w = whitening(f)
        y = f @ w
        sy = y.norm()
        if sy > 1e-6:
            w = w * (f.norm() / sy)          # 避免白化放大导致重构爆炸
        self.weight.copy_(w)

    @property
    def n_trainable(self) -> int:
        return sum(p.numel() for p in self.parameters())


@torch.no_grad()
def cca_stat(tokens: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
    """跨模态 token 的平均平方相关（监控用；detach，不参与反传）。"""
    x = tokens.float()
    if mask is not None:
        x = x * mask.float().unsqueeze(-1)
    x = x - x.mean(dim=1, keepdim=True)
    x = x / (x.norm(dim=-1, keepdim=True) + 1e-6)
    sim = torch.einsum("bmd,bnd->bmn", x, x)           # (B,M,M)
    m = sim.shape[-1]
    if m < 2:
        return tokens.new_zeros(())
    eye = torch.eye(m, device=sim.device, dtype=sim.dtype)
    off = sim * (1.0 - eye)
    return off.sum() / (sim.shape[0] * m * (m - 1))
