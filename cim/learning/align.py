"""L2 模态对齐损失。

可换机制：
- contrastive: InfoNCE，同一时刻不同模态 token 应相似（M1 默认，走梯度）
- cca        : 跨模态相关统计（无梯度；投影由 fit 拟合，本项仅作监控）
"""
import torch
import torch.nn.functional as F

from .cca import cca_stat


def align_loss(tokens, mask=None, mode="contrastive", tau=0.1):
    if mode == "cca":
        return cca_stat(tokens, mask)
    if mode != "contrastive":
        raise ValueError(f"未知 align mode: {mode}")

    # 取前两个模态做双向 InfoNCE（对齐思路.md 的 anchors/positives 写法）
    x = F.normalize(tokens, dim=-1)
    a, p = x[:, 0], x[:, 1]
    logits = a @ p.transpose(0, 1) / tau
    labels = torch.arange(tokens.shape[0], device=tokens.device)
    return 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.t(), labels))
