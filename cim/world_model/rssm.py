"""L1 世界模型：轻量 RSSM 变体（GRU + 离散随机状态 + 预测头）。

接口边界：
    init_state / observe / imagine / decode / predict_reward /
    predict_continue / counterfactual_obs
唯一绕不开梯度的层（ELBO 反传）。
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


def straight_through(logits, z_cat, z_dim):
    """离散 z 的直通采样：onehot + (probs - probs.detach())。"""
    b = logits.shape[0]
    probs = F.softmax(logits.float().view(b, z_cat, z_dim), dim=-1)
    idx = torch.distributions.Categorical(probs=probs).sample()
    onehot = F.one_hot(idx, z_dim).to(probs.dtype)
    z = onehot + probs - probs.detach()
    return z.reshape(b, z_cat * z_dim).to(logits.dtype), probs


def categorical_kl(post_logits, prior_logits, z_cat, z_dim, free_bits):
    """KL(q||p)，按类别做 free-bits 下限，防后验坍缩。"""
    post = F.softmax(post_logits.float().view(-1, z_cat, z_dim), dim=-1)
    prior = F.softmax(prior_logits.float().view(-1, z_cat, z_dim), dim=-1)
    kl = (post * (torch.log(post + 1e-8) - torch.log(prior + 1e-8))).sum(dim=-1)
    kl = torch.clamp(kl, min=free_bits)
    return kl.sum(dim=-1)


class RSSM(nn.Module):
    def __init__(self, cfg, embed_dim):
        super().__init__()
        self.cfg = cfg
        self.embed_dim = embed_dim
        self.z_total = cfg.z_cat * cfg.z_dim
        self.gru = nn.GRUCell(self.z_total + cfg.action_dim, cfg.h_dim)
        self.prior = nn.Sequential(
            nn.Linear(cfg.h_dim, cfg.hidden), nn.ELU(), nn.Linear(cfg.hidden, self.z_total)
        )
        self.post = nn.Sequential(
            nn.Linear(cfg.h_dim + embed_dim, cfg.hidden),
            nn.ELU(),
            nn.Linear(cfg.hidden, self.z_total),
        )
        self.decoder = nn.Sequential(
            nn.Linear(cfg.h_dim + self.z_total, cfg.hidden),
            nn.ELU(),
            nn.Linear(cfg.hidden, embed_dim),
        )
        self.reward_head = nn.Sequential(
            nn.Linear(cfg.h_dim + self.z_total, cfg.hidden), nn.ELU(), nn.Linear(cfg.hidden, 1)
        )
        self.continue_head = nn.Sequential(
            nn.Linear(cfg.h_dim + self.z_total, cfg.hidden), nn.ELU(), nn.Linear(cfg.hidden, 1)
        )
        self.counterfactual = nn.Sequential(
            nn.Linear(cfg.h_dim + self.z_total + cfg.action_dim, cfg.hidden),
            nn.ELU(),
            nn.Linear(cfg.hidden, embed_dim),
        )

    def init_state(self, batch, device):
        h = torch.zeros(batch, self.cfg.h_dim, device=device)
        z = torch.zeros(batch, self.z_total, device=device)
        return h, z

    def _recur(self, h, z, a):
        return self.gru(torch.cat([z, a], dim=-1), h)

    def observe(self, o_embed, a, h, z):
        """后验修正：用观测更新隐状态。"""
        h = self._recur(h, z, a)
        prior_logits = self.prior(h)
        post_logits = self.post(torch.cat([h, o_embed], dim=-1))
        z, _ = straight_through(post_logits, self.cfg.z_cat, self.cfg.z_dim)
        return h, z, prior_logits, post_logits

    def imagine(self, a, h, z):
        """先验 rollout：无观测，想象力训练用（M3）。"""
        h = self._recur(h, z, a)
        prior_logits = self.prior(h)
        z, _ = straight_through(prior_logits, self.cfg.z_cat, self.cfg.z_dim)
        return h, z

    def decode(self, h, z):
        return self.decoder(torch.cat([h, z], dim=-1))

    def predict_reward(self, h, z):
        return self.reward_head(torch.cat([h, z], dim=-1)).squeeze(-1)

    def predict_continue(self, h, z):
        return self.continue_head(torch.cat([h, z], dim=-1)).squeeze(-1)

    def counterfactual_obs(self, h, z, a):
        """反事实头：预测候选动作 a 下的下一步观测嵌入。"""
        return self.counterfactual(torch.cat([h, z, a], dim=-1))
