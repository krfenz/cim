"""L2 听觉编码器：1D 卷积 + Mel 频谱。"""
import torch.nn as nn


class AudioConv(nn.Module):
    def __init__(self, cfg, dim):
        super().__init__()
        c = cfg.channels
        self.net = nn.Sequential(
            nn.Conv1d(cfg.mel_bins, c, 3, padding=1),
            nn.GELU(),
            nn.Conv1d(c, c * 2, 3, padding=1),
            nn.GELU(),
            nn.Conv1d(c * 2, dim, 3, padding=1),
            nn.GELU(),
        )

    def forward(self, x):
        return self.net(x).mean(dim=-1)
