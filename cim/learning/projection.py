"""L2 投影层：模态特定特征 -> 共享 token 空间。

可换机制：
- grad: 可训线性投影（M1 默认）
- cca : 白化线性解，无梯度（M2；由 :meth:`MultiSensoryEncoder.fit` 拟合）
"""
import torch.nn as nn

from .cca import CCAProjection


def build_projection(mode, dim):
    if mode == "grad":
        return nn.Linear(dim, dim)
    if mode == "cca":
        return CCAProjection(dim)
    raise ValueError(f"未知 projection mode: {mode}")
