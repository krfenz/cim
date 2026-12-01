"""L3<->L4 闭环：α=0 解耦 + 梯度流健康。"""
import os

import torch

from cim.cim import CIM
from cim.config import load_config
from cim.data.synthetic import SyntheticWorld
from cim.learning.salience import ManualSalience

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TINY = os.path.join(ROOT, "configs", "tiny.yaml")


def test_alpha_zero_decouples_pred_err():
    """α=0 时，pred_err 变化不影响显著性（闭环解耦）。"""
    cand = torch.randn(2, 5, 8)
    intent = torch.zeros(2, 4)
    s1 = ManualSalience(0.0)(cand, intent, torch.tensor(0.0))
    s2 = ManualSalience(0.0)(cand, intent, torch.tensor(5.0))
    assert torch.allclose(s1, s2)


def test_gradients_flow_and_l3_paramless():
    cfg = load_config(TINY)
    cfg.train.amp = False
    model = CIM(cfg)
    world = SyntheticWorld(cfg)
    batch = world.sample(2, 4, torch.device("cpu"))
    parts = model.compute_losses(batch.obs, batch.action, batch.reward, batch.cont)
    total = sum(parts.values())
    total.backward()

    assert sum(p.numel() for p in model.workspace.parameters()) == 0
    assert model.world_model.gru.weight_hh.grad is not None
    assert model.encoder.vision.patch_embed.weight.grad is not None
    assert model.self_model.gru.weight_hh_l0.grad is not None
