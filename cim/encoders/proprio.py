"""L2 本体感觉编码器：2 层 MLP。"""
import torch.nn as nn


class ProprioMLP(nn.Module):
    def __init__(self, cfg, dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(cfg.dim, dim),
            nn.GELU(),
            nn.Linear(dim, dim),
        )

    def forward(self, x):
        return self.net(x)
