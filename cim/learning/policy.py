"""行为学习（Actor-Critic）：只看 L3 广播内容。

可换机制：
- interface_only / random : 仅接口，随机动作（M1 默认）
- grad_ac                 : 梯度 Actor-Critic（M3 想象力 RL）
- es                      : 进化策略优化的线性 actor（M2，参数不参与反传）
- mcts                    : 用世界模型想象做浅层前瞻搜索（M2，无梯度）
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class PolicyBase(nn.Module):
    def act(self, broadcast, h=None, z=None):
        raise NotImplementedError


class RandomPolicy(PolicyBase):
    """M1 占位：随机 one-hot 动作，保证主循环可跑。"""

    def __init__(self, action_dim):
        super().__init__()
        self.action_dim = action_dim

    @torch.no_grad()
    def act(self, broadcast, h=None, z=None):
        b = broadcast.shape[0]
        idx = torch.randint(0, self.action_dim, (b,), device=broadcast.device)
        return F.one_hot(idx, self.action_dim).to(broadcast.dtype)


class GradACPolicy(PolicyBase):
    """Dreamer 式 Actor-Critic（M3 想象力 RL）。

    想象力中无观测，actor 直接读 L1 隐状态 ``[h, z]``（与 L3 广播同角色）。
    """

    def __init__(self, state_dim, action_dim):
        super().__init__()
        self.actor = nn.Sequential(nn.Linear(state_dim, state_dim), nn.ELU(),
                                   nn.Linear(state_dim, action_dim))
        self.value = nn.Sequential(nn.Linear(state_dim, state_dim), nn.ELU(),
                                   nn.Linear(state_dim, 1))

    def act(self, state, h=None, z=None):
        return torch.softmax(self.actor(state), dim=-1)

    def distribution(self, state):
        return torch.distributions.Categorical(probs=self.act(state))

    def values(self, state):
        return self.value(state).squeeze(-1)


class ESPolicy(PolicyBase):
    """线性 actor，权重由 ES 优化（``requires_grad=False``）。"""

    def __init__(self, dim, action_dim):
        super().__init__()
        self.net = nn.Linear(dim, action_dim)
        for p in self.net.parameters():
            p.requires_grad_(False)
        self.action_dim = action_dim

    def act(self, broadcast, h=None, z=None):
        return torch.softmax(self.net(broadcast), dim=-1)

    @property
    def es_dim(self) -> int:
        return sum(p.numel() for p in self.net.parameters())

    def es_vector(self) -> np.ndarray:
        return torch.cat([p.detach().reshape(-1) for p in self.net.parameters()]).cpu().numpy()

    @torch.no_grad()
    def set_es_vector(self, v) -> None:
        v = torch.as_tensor(np.asarray(v, dtype=np.float32), device=self.net.weight.device)
        i = 0
        for p in self.net.parameters():
            n = p.numel()
            p.copy_(v[i:i + n].reshape(p.shape))
            i += n


class MCTSPolicy(PolicyBase):
    """浅层前瞻：用世界模型想象 + 奖励/继续头对每个动作打分（无梯度）。

    候选 = 全部 one-hot 动作；深度 ``depth`` 内沿同一动作贪心 rollout。
    """

    def __init__(self, action_dim, world_model=None, depth: int = 2, gamma: float = 0.99):
        super().__init__()
        self.action_dim = action_dim
        self.wm = world_model
        self.depth = max(1, int(depth))
        self.gamma = float(gamma)

    @torch.no_grad()
    def act(self, broadcast, h=None, z=None):
        b = broadcast.shape[0]
        dev = broadcast.device
        if h is None or z is None or self.wm is None:
            idx = torch.randint(0, self.action_dim, (b,), device=dev)
            return F.one_hot(idx, self.action_dim).to(broadcast.dtype)

        best = torch.full((b,), -1e9, device=dev)
        best_a = torch.zeros(b, self.action_dim, device=dev)
        for k in range(self.action_dim):
            idx = torch.full((b,), k, device=dev, dtype=torch.long)
            a = F.one_hot(idx, self.action_dim).to(broadcast.dtype)
            score = self._rollout(a, h, z)
            better = score > best
            best = torch.where(better, score, best)
            best_a = torch.where(better.unsqueeze(-1), a, best_a)
        return best_a

    def _rollout(self, a, h, z):
        total = torch.zeros(h.shape[0], device=h.device)
        disc = torch.ones_like(total)
        hh, zz = h, z
        for _ in range(self.depth):
            hh, zz = self.wm.imagine(a, hh, zz)
            r = self.wm.predict_reward(hh, zz)
            cont = torch.sigmoid(self.wm.predict_continue(hh, zz))
            total = total + disc * r
            disc = disc * self.gamma * cont
        return total


def build_policy(cfg, world_model=None):
    mode = cfg.learning.policy
    action_dim = cfg.world_model.action_dim
    if mode in ("interface_only", "random"):
        return RandomPolicy(action_dim)
    if mode == "grad_ac":
        state_dim = cfg.world_model.h_dim + cfg.world_model.z_cat * cfg.world_model.z_dim
        return GradACPolicy(state_dim, action_dim)
    if mode == "es":
        return ESPolicy(cfg.encoder.token_dim, action_dim)
    if mode == "mcts":
        return MCTSPolicy(action_dim, world_model=world_model,
                          depth=getattr(cfg.train, "imagine_horizon", 2),
                          gamma=getattr(cfg.train, "gamma", 0.99))
    raise ValueError(f"未知 policy mode: {mode}")
