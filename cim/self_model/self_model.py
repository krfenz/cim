"""L4 自模型：自我预测 + 意图 + 元认知。

闭环解耦：pred_err 只喂 L_meta；
α=0 时不回注 L3。自预测目标 h.detach()，避免 L1/L4 互相刷分。
"""
import torch
import torch.nn as nn


class SelfModel(nn.Module):
    def __init__(self, cfg, dim):
        super().__init__()
        self.h_dim = cfg.h_dim
        self.intent_dim = cfg.intent_dim
        self.gru = nn.GRU(dim, cfg.h_dim, batch_first=True)
        self.self_pred = nn.Linear(cfg.h_dim, cfg.h_dim)
        self.intent = nn.Linear(cfg.h_dim, cfg.intent_dim)
        self.meta = nn.Linear(cfg.h_dim, 1)

    def init_state(self, batch, device):
        return torch.zeros(batch, self.h_dim, device=device)

    def forward(self, broadcast, h_prev):
        # broadcast (B, M, D) 作为序列输入；h_prev (B, h_dim) 作为初始隐状态
        _, hn = self.gru(broadcast, h_prev.unsqueeze(0))
        h = hn.squeeze(0)
        h_next_pred = self.self_pred(h)
        intent = torch.tanh(self.intent(h))
        uncertainty = torch.sigmoid(self.meta(h)).squeeze(-1)
        return h_next_pred, intent, uncertainty, h


class CausalGate(nn.Module):
    """因果分离门：估计本步隐状态变化由 ``self``（自身输出/动作）引起的比例 g∈[0,1]。

    输入 [h_prev, h_curr, h_self, action, o_embed]；用来源 role 标签做 BCE 监督，
    从而学到“哪些变化是我造成的、哪些是外部环境造成的”这条因果边界。
    ``o_embed`` 携带来源嵌入，是判断“本步输入来自谁”的关键线索。
    """

    def __init__(self, h_dim, action_dim, embed_dim, hidden: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(h_dim * 3 + action_dim + embed_dim, hidden),
            nn.ELU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, h_prev, h_curr, h_self, action, o_embed):
        # 门只做“读出发送者”，梯度不回流主干（否则因果损失会扭曲表示、抬高 recon）
        x = torch.cat([h_prev.detach(), h_curr.detach(), h_self.detach(),
                       action.detach(), o_embed.detach()], dim=-1)
        return torch.sigmoid(self.net(x)).squeeze(-1)
