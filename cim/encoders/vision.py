"""L2 视觉编码器：小型 ViT（64x64, patch 8）。"""
import torch
import torch.nn as nn

from .blocks import ViTBlock


class SmallViT(nn.Module):
    def __init__(self, cfg, dim):
        super().__init__()
        self.patch_embed = nn.Conv2d(3, dim, cfg.patch, cfg.patch)
        n = (cfg.img_size // cfg.patch) ** 2
        self.pos = nn.Parameter(torch.zeros(1, n, dim))
        self.blocks = nn.ModuleList(
            [ViTBlock(dim, cfg.heads, cfg.mlp_ratio) for _ in range(cfg.depth)]
        )
        self.norm = nn.LayerNorm(dim)

    def forward(self, x):
        x = self.patch_embed(x).flatten(2).transpose(1, 2)  # (B, n, dim)
        x = x + self.pos
        for blk in self.blocks:
            x = blk(x)
        return self.norm(x).mean(dim=1)
