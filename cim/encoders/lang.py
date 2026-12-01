"""L2 语言编码器：把冻结的文本向量（hash / bge）投影到共享 token 空间。

语言模态吃的是**外部冻结编码器**产出的稠密向量（bge / hash），本身只做一个小的
可学习投影（在线迭代学习时更新）。

来源（self/world）作为**独立嵌入**在统一编码器里加到 token 上（见 ``unified.py``），
与语义向量解耦，不改 ``embed_dim``、不污染 bge 向量。
"""
import torch.nn as nn


class LangEncoder(nn.Module):
    def __init__(self, cfg, dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(cfg.embed_dim, dim),
            nn.GELU(),
            nn.Linear(dim, dim),
        )

    def forward(self, x):
        return self.net(x)
