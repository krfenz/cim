"""L3 全局工作空间：容量受限竞争 + 广播 + 衰减槽位。

M1 规则写死：
    K=7 / γ=0.9 / 手工显著性 ‖e_i‖ / 恒等注意力（零可训参数）/ α=0
"""
import math

import torch
import torch.nn as nn


class GlobalWorkspace(nn.Module):
    def __init__(self, cfg, dim):
        super().__init__()
        self.capacity = cfg.capacity
        self.decay = cfg.decay
        self.dim = dim
        if cfg.learnable_attn:
            self.query = nn.Linear(dim, dim)
            self.key = nn.Linear(dim, dim)
            self.value = nn.Linear(dim, dim)
        else:
            # 恒等投影 -> L3 无可训参数
            self.query = self.key = self.value = None

    def init_slots(self, batch, device):
        return torch.zeros(batch, self.capacity, self.dim, device=device)

    def forward(self, tokens, slots, salience):
        """tokens (B,M,D) + slots (B,K,D) -> broadcast (B,M,D), slots_out (B,K,D)。"""
        cand = torch.cat([tokens, slots], dim=1)
        k = min(self.capacity, cand.shape[1])
        top_idx = salience.topk(k, dim=-1).indices
        new_slots = torch.gather(cand, 1, top_idx.unsqueeze(-1).expand(-1, -1, self.dim))

        # 意识流连续性：衰减记忆
        slots_out = self.decay * slots + (1.0 - self.decay) * new_slots

        q = tokens if self.query is None else self.query(tokens)
        kk = slots_out if self.key is None else self.key(slots_out)
        v = slots_out if self.value is None else self.value(slots_out)
        attn = torch.softmax(q @ kk.transpose(-1, -2) / math.sqrt(self.dim), dim=-1)
        broadcast = attn @ v
        return broadcast, slots_out, attn
