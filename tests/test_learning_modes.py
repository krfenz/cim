"""M2：梯度-free 替代（CCA / ES / MCTS）——形状 / 零梯度 / 可切换。"""
import os

import numpy as np
import torch

from cim.cim import CIM
from cim.config import load_config
from cim.data.synthetic import SyntheticWorld
from cim.learning.cca import CCAProjection, cca_stat, whitening
from cim.learning.es import EvolutionStrategy
from cim.learning.policy import ESPolicy, MCTSPolicy
from cim.learning.salience import ESSalience

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TINY = os.path.join(ROOT, "configs", "tiny.yaml")


def _tiny_cfg(**learning):
    cfg = load_config(TINY)
    cfg.train.amp = False
    for k, v in learning.items():
        setattr(cfg.learning, k, v)
    return cfg


def test_whitening_decorrelates():
    x = torch.randn(256, 8)
    w = whitening(x)
    y = x @ w
    cov = (y.t() @ y) / (y.shape[0] - 1)
    off = cov - torch.diag(torch.diagonal(cov))
    assert off.abs().max() < 0.1          # 去相关
    assert (torch.diagonal(cov) > 0).all()


def test_cca_projection_has_no_trainable_params():
    p = CCAProjection(16)
    assert p.n_trainable == 0
    before = p.weight.clone()
    p.fit(torch.randn(32, 16))
    assert not torch.allclose(before, p.weight)
    assert p(torch.randn(4, 16)).shape == (4, 16)


def test_cca_stat_is_finite():
    tokens = torch.randn(2, 4, 8)
    mask = torch.ones(2, 4)
    assert torch.isfinite(cca_stat(tokens, mask))


def test_evolution_strategy_updates_theta():
    es = EvolutionStrategy(dim=4, sigma=0.1, lr=0.5, pop=8, seed=0)
    cands, eps = es.ask()
    assert len(cands) == 8
    rewards = [float(np.dot(p, np.array([1, 0, 0, 0]))) for p, _ in cands]
    es.tell(eps, rewards)
    assert np.abs(es.theta).sum() > 0


def test_es_salience_roundtrip_and_no_grad():
    s = ESSalience(8, 4)
    assert all(not p.requires_grad for p in s.parameters())
    v = s.es_vector()
    s.set_es_vector(v + 1.0)
    assert np.allclose(s.es_vector(), v + 1.0, atol=1e-5)
    out = s(torch.randn(2, 5, 8), torch.randn(2, 4), torch.tensor(0.3))
    assert out.shape == (2, 5)


def test_es_and_mcts_policy_shapes():
    es = ESPolicy(dim=16, action_dim=8)
    assert all(not p.requires_grad for p in es.parameters())
    probs = es.act(torch.randn(3, 16))
    assert probs.shape == (3, 8)
    assert torch.allclose(probs.sum(-1), torch.ones(3), atol=1e-5)

    cfg = _tiny_cfg(policy="mcts")
    model = CIM(cfg)
    h, z = model.world_model.init_state(3, torch.device("cpu"))
    a = model.policy.act(torch.randn(3, cfg.encoder.token_dim), h, z)
    assert a.shape == (3, cfg.world_model.action_dim)
    assert torch.allclose(a.sum(-1), torch.ones(3), atol=1e-5)


def test_cim_with_nograd_modes_backward():
    cfg = _tiny_cfg(projection="cca", align="cca", salience="es", policy="es")
    model = CIM(cfg)
    world = SyntheticWorld(cfg)
    batch = world.sample(2, 4, torch.device("cpu"))
    model.fit_nograd(batch.obs)
    parts = model.compute_losses(batch.obs, batch.action, batch.reward, batch.cont)
    sum(parts.values()).backward()

    # L3 工作空间仍零参数；CCA 投影无可训参数
    assert sum(p.numel() for p in model.workspace.parameters()) == 0
    assert all(getattr(p, "n_trainable", 0) == 0 for p in model.encoder.projections.values())
    # ES 参数不参与反传
    assert all(p.grad is None for p in model.salience.parameters())
