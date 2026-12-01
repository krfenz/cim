"""L3 容量约束 / 衰减 / 零参数。"""
import torch

from cim.config import load_config
from cim.learning.salience import ManualSalience
from cim.workspace.gws import GlobalWorkspace


def test_capacity_and_broadcast():
    cfg = load_config()
    d = cfg.encoder.token_dim
    ws = GlobalWorkspace(cfg.workspace, d)
    tokens = torch.randn(3, 4, d)
    slots = ws.init_slots(3, torch.device("cpu"))
    cand = torch.cat([tokens, slots], dim=1)
    sal = ManualSalience(cfg.workspace.pred_err_gain)(
        cand, torch.zeros(3, cfg.self_model.intent_dim), torch.tensor(0.0)
    )
    broadcast, slots_out, attn = ws(tokens, slots, sal)
    assert broadcast.shape == (3, 4, d)
    assert slots_out.shape == (3, cfg.workspace.capacity, d)
    assert attn.shape == (3, 4, cfg.workspace.capacity)
    assert torch.isfinite(broadcast).all()


def test_slot_stability_when_slots_win():
    """槽位范数严格递减且远大于 token 时，Top-K 全选槽位且顺序不变，
    衰减更新 slot = γ·slot + (1-γ)·slot 应保持槽位不变。"""
    cfg = load_config()
    d = cfg.encoder.token_dim
    ws = GlobalWorkspace(cfg.workspace, d)
    k = cfg.workspace.capacity
    tokens = torch.randn(2, 4, d) * 0.01
    base = torch.randn(2, k, d)
    scale = torch.arange(k, 0, -1).float().view(1, k, 1)  # 范数 7,6,...,1
    slots = base / base.norm(dim=-1, keepdim=True) * scale
    sal = torch.cat([tokens.norm(dim=-1), slots.norm(dim=-1)], dim=1)
    _, slots_out, _ = ws(tokens, slots, sal)
    assert torch.allclose(slots_out, slots, atol=1e-4)


def test_l3_has_no_trainable_params():
    cfg = load_config()
    ws = GlobalWorkspace(cfg.workspace, cfg.encoder.token_dim)
    assert sum(p.numel() for p in ws.parameters()) == 0
