"""L3 显著性打分：候选 token 的"重要性"。

可换机制：
- manual : 手工规则 ‖e_i‖₂，无参数（M1 默认；**不是随机**）
- learned: 可训 MLP（走梯度，M1 可开）
- es     : 进化策略优化的小打分器（M2；参数不参与反传）

> ``pred_err`` 增益 α 由 ``cfg.workspace.pred_err_gain`` 给出（M1 为 0；M3 阶段2 开启）。
"""
import numpy as np
import torch
import torch.nn as nn


class ManualSalience(nn.Module):
    """手工显著性 = token 的 L2 范数；pred_err 增益 α 默认 0（M1 解耦）。"""

    def __init__(self, gain=0.0):
        super().__init__()
        self.gain = float(gain)

    def forward(self, candidates, intent, pred_err):
        s = candidates.norm(dim=-1)
        return s * (1.0 + self.gain * pred_err)


class LearnedSalience(nn.Module):
    """可训显著性打分器（需要少量梯度）。"""

    def __init__(self, dim, intent_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim + intent_dim, dim),
            nn.ELU(),
            nn.Linear(dim, 1),
        )

    def forward(self, candidates, intent, pred_err):
        i = intent.unsqueeze(1).expand(-1, candidates.shape[1], -1)
        s = self.net(torch.cat([candidates, i], dim=-1)).squeeze(-1)
        return torch.sigmoid(s)


class ESSalience(nn.Module):
    """线性显著性打分器，权重由 ES 优化（``requires_grad=False``，不参与反传）。"""

    def __init__(self, dim, intent_dim, gain=0.0):
        super().__init__()
        self.gain = float(gain)
        self.w = nn.Parameter(torch.zeros(dim + intent_dim), requires_grad=False)
        self.b = nn.Parameter(torch.zeros(1), requires_grad=False)
        nn.init.normal_(self.w, std=0.02)

    def forward(self, candidates, intent, pred_err):
        i = intent.unsqueeze(1).expand(-1, candidates.shape[1], -1)
        x = torch.cat([candidates, i], dim=-1)
        s = torch.sigmoid(x @ self.w + self.b)
        return s * (1.0 + self.gain * pred_err)

    # ------------------------------------------------------------------ ES 接口
    @property
    def es_dim(self) -> int:
        return self.w.numel() + self.b.numel()

    def es_vector(self) -> np.ndarray:
        return torch.cat([self.w.detach(), self.b.detach()]).cpu().numpy().astype(np.float32)

    @torch.no_grad()
    def set_es_vector(self, v) -> None:
        v = torch.as_tensor(np.asarray(v, dtype=np.float32), dtype=self.w.dtype,
                            device=self.w.device)
        n = self.w.numel()
        self.w.copy_(v[:n])
        self.b.copy_(v[n:n + 1])


def build_salience(cfg):
    mode = cfg.learning.salience
    gain = cfg.workspace.pred_err_gain
    if mode == "manual":
        return ManualSalience(gain=gain)
    if mode == "learned":
        return LearnedSalience(cfg.encoder.token_dim, cfg.self_model.intent_dim)
    if mode == "es":
        return ESSalience(cfg.encoder.token_dim, cfg.self_model.intent_dim, gain=gain)
    raise ValueError(f"未知 salience mode: {mode}")
