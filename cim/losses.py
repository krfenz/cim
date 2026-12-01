"""多损失联合。"""
import torch
import torch.nn.functional as F

from .learning.align import align_loss


def recon_loss(decoded, target):
    return F.mse_loss(decoded, target.detach())


def reward_loss(pred, target):
    return F.mse_loss(pred, target)


def continue_loss(logits, target):
    return F.binary_cross_entropy_with_logits(logits, target)


def sparse_loss(salience):
    """广播稀疏：KL(salience 分布 || 均匀分布)。"""
    p = F.softmax(salience, dim=-1)
    log_p = torch.log(p + 1e-8)
    log_u = -torch.log(torch.tensor(p.shape[-1], dtype=p.dtype, device=p.device))
    return (p * (log_p - log_u)).sum(dim=-1).mean()


def self_loss(pred, target):
    return F.mse_loss(pred, target.detach())


def meta_loss(uncertainty, pred_err):
    """元认知校准：不确定性应匹配实际预测误差（逐样本）。"""
    return F.mse_loss(uncertainty, pred_err.detach())


def total_loss(parts, cfg):
    w = cfg.loss
    total = (
        w.wm * parts["wm"]
        + w.align * parts["align"]
        + w.sparse * parts["sparse"]
        + w.self * parts["self"]
        + w.meta * parts["meta"]
    )
    if "rl" in parts:
        total = total + w.rl * parts["rl"]
    return total
