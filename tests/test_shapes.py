"""形状与损失有限性。"""
import os

import torch

from cim.cim import CIM
from cim.config import load_config
from cim.data.synthetic import SyntheticWorld

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TINY = os.path.join(ROOT, "configs", "tiny.yaml")


def tiny_cfg():
    cfg = load_config(TINY)
    cfg.train.amp = False
    return cfg


def test_forward_losses_finite():
    cfg = tiny_cfg()
    model = CIM(cfg)
    world = SyntheticWorld(cfg)
    batch = world.sample(2, 4, torch.device("cpu"))
    parts = model.compute_losses(batch.obs, batch.action, batch.reward, batch.cont)
    assert set(parts) == {"wm", "align", "sparse", "self", "meta"}
    for v in parts.values():
        assert torch.isfinite(v)


def test_encoder_token_shapes():
    cfg = tiny_cfg()
    model = CIM(cfg)
    world = SyntheticWorld(cfg)
    batch = world.sample(2, 4, torch.device("cpu"))
    tokens, mask = model.encoder({m: batch.obs[m][:, 0] for m in batch.obs})
    assert tokens.shape == (2, 4, cfg.encoder.token_dim)
    assert mask.shape == (2, 4)


def test_rssm_observe_imagine():
    cfg = tiny_cfg()
    model = CIM(cfg)
    b, d = 2, cfg.encoder.token_dim
    h, z = model.world_model.init_state(b, torch.device("cpu"))
    a = torch.zeros(b, cfg.world_model.action_dim)
    o = torch.randn(b, d)
    h2, z2, pri, post = model.world_model.observe(o, a, h, z)
    assert h2.shape == (b, cfg.world_model.h_dim)
    assert z2.shape == (b, cfg.world_model.z_cat * cfg.world_model.z_dim)
    assert pri.shape == post.shape == z2.shape
    h3, z3 = model.world_model.imagine(a, h2, z2)
    assert h3.shape == h2.shape and z3.shape == z2.shape
