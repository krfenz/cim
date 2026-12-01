"""玩具世界（零下载）：共享隐结构的多模态流，用于验证统一隐空间。

状态: pos(2) / vel(2) / target(2)；动作 = 8 方向 one-hot。
视觉 64x64（红=自己，绿=目标）；听觉 Mel 峰值随 pos.x；语言 = pos 的稠密向量；
本体 = [pos, vel, target]；奖励 = -‖pos-target‖。
"""
from dataclasses import dataclass

import torch
import torch.nn.functional as F

_DIRS = torch.tensor(
    [
        [1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0],
        [1.0, 1.0], [-1.0, 1.0], [1.0, -1.0], [-1.0, -1.0],
    ]
)


@dataclass
class SyntheticBatch:
    obs: dict
    action: torch.Tensor
    reward: torch.Tensor
    cont: torch.Tensor


class SyntheticWorld:
    def __init__(self, cfg):
        self.img = cfg.encoder.vision.img_size
        self.mel = cfg.encoder.audio.mel_bins
        self.frames = cfg.encoder.audio.frames
        self.proprio_dim = cfg.encoder.proprio.dim
        self.lang_dim = cfg.encoder.lang.embed_dim
        self.action_dim = cfg.world_model.action_dim
        # 固定随机投影：pos(2) -> 稠密语言向量（零下载，跨调用一致）
        g = torch.Generator().manual_seed(0)
        self._lang_proj = torch.randn(2, self.lang_dim, generator=g) / (self.lang_dim ** 0.5)

    def _render(self, pos, target):
        b, s = pos.shape[0], self.img
        img = torch.zeros(b, 3, s, s)
        r = max(1, s // 8)
        r2 = max(1, s // 16)
        for i in range(b):
            x = int(((pos[i, 0] + 1) * 0.5 * (s - 1)).clamp(0, s - 1))
            y = int(((pos[i, 1] + 1) * 0.5 * (s - 1)).clamp(0, s - 1))
            tx = int(((target[i, 0] + 1) * 0.5 * (s - 1)).clamp(0, s - 1))
            ty = int(((target[i, 1] + 1) * 0.5 * (s - 1)).clamp(0, s - 1))
            img[i, 0, max(0, y - r):y + r, max(0, x - r):x + r] = 1.0
            img[i, 1, max(0, ty - r2):ty + r2, max(0, tx - r2):tx + r2] = 1.0
        return img

    def _audio(self, pos):
        bins = torch.linspace(-1, 1, self.mel).unsqueeze(0)
        spec = torch.exp(-((bins - pos[:, 0:1]) ** 2) / 0.05)
        return spec.unsqueeze(-1).expand(-1, -1, self.frames)

    def _lang(self, pos):
        return torch.tanh(pos @ self._lang_proj)

    def sample(self, batch, seq_len, device):
        pos = torch.rand(batch, 2) * 2 - 1
        vel = torch.zeros(batch, 2)
        target = torch.rand(batch, 2) * 2 - 1
        dirs = _DIRS

        obs = {m: [] for m in ("vision", "audio", "proprio", "lang")}
        actions, rewards, conts = [], [], []
        for _ in range(seq_len):
            a_idx = torch.randint(0, self.action_dim, (batch,))
            a_onehot = F.one_hot(a_idx, self.action_dim).float()
            vel = 0.9 * vel + 0.1 * dirs[a_idx]
            pos = (pos + vel * 0.1).clamp(-1, 1)

            obs["vision"].append(self._render(pos, target))
            obs["audio"].append(self._audio(pos))
            obs["proprio"].append(torch.cat([pos, vel, target], dim=-1))
            obs["lang"].append(self._lang(pos))
            actions.append(a_onehot)
            rewards.append(-(pos - target).norm(dim=-1))
            conts.append(torch.ones(batch))

        obs = {m: torch.stack(v, dim=1).to(device) for m, v in obs.items()}
        return SyntheticBatch(
            obs=obs,
            action=torch.stack(actions, dim=1).to(device),
            reward=torch.stack(rewards, dim=1).to(device),
            cont=torch.stack(conts, dim=1).to(device),
        )
