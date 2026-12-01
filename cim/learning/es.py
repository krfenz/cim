"""通用进化策略（ES）：无梯度优化小参数向量（M2）。

镜像采样 (1+λ) 估计梯度：``∇ ≈ (r₊ - r₋)·ε / (2σ)``，配合秩归一化更稳。
用于显著性打分器与行为策略——参数 ``requires_grad=False``，不参与反向传播。
"""
from __future__ import annotations

import numpy as np


class EvolutionStrategy:
    def __init__(self, dim: int, sigma: float = 0.1, lr: float = 0.1,
                 pop: int = 16, seed: int = 0):
        self.dim = int(dim)
        self.sigma = float(sigma)
        self.lr = float(lr)
        self.pop = max(2, int(pop) - (int(pop) % 2))   # 偶数，镜像成对
        self.rng = np.random.default_rng(seed)
        self.theta = np.zeros(self.dim, dtype=np.float32)

    def ask(self) -> tuple[list[tuple[np.ndarray, int]], np.ndarray]:
        """返回候选 ``[(params, pair_id)]`` 与噪声 ``eps (half, D)``。"""
        half = self.pop // 2
        eps = self.rng.standard_normal((half, self.dim)).astype(np.float32)
        cands: list[tuple[np.ndarray, int]] = []
        for i in range(half):
            cands.append((self.theta + self.sigma * eps[i], i))
            cands.append((self.theta - self.sigma * eps[i], i))
        return cands, eps

    def tell(self, eps: np.ndarray, rewards) -> float:
        """用镜像对的适应度更新 ``theta``，返回本轮平均适应度。"""
        r = np.asarray(rewards, dtype=np.float32).reshape(self.pop // 2, 2)
        rank = np.zeros_like(r)
        for j in range(2):
            order = np.argsort(-r[:, j])
            rank[order, j] = np.arange(len(order), dtype=np.float32)
        rank = rank / max(1.0, self.pop / 2 - 1.0) - 0.5
        grad = ((rank[:, 0:1] - rank[:, 1:2]) * eps).mean(axis=0)
        self.theta = (self.theta + self.lr * grad / self.sigma).astype(np.float32)
        return float(r.mean())

    def state_dict(self) -> dict:
        return {"theta": self.theta.copy(), "dim": self.dim}

    def load_state_dict(self, state: dict) -> None:
        self.theta = np.asarray(state["theta"], dtype=np.float32)
