"""语音壳 / 感官前端的无硬件、无网络单测。"""
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_voice_config_loads():
    from voice.config import load_config

    cfg = load_config(os.path.join(ROOT, "configs", "voice.yaml"))
    assert cfg.cim.embed == "bge"
    assert cfg.cim.policy in ("interface_only", "es", "mcts")
    assert 0.0 <= cfg.cim.pred_err_gain
    assert hasattr(cfg, "camera") and hasattr(cfg.ears, "emit_audio")


def test_expression_mapping_bounds():
    from voice.mind.expression import ExpressionController

    ec = ExpressionController()
    for pe, unc in ((0.0, 0.0), (1.5, 0.1), (0.2, 0.9)):
        s = ec.style(pe, unc)
        assert s.rate.endswith("%") and s.pitch.endswith("Hz") and s.volume.endswith("%")
        assert s.emotion in ("neutral", "surprised", "hesitant")


def test_hash_embedder_dim_and_determinism():
    from voice.mind.embedder import HASH_DIM, TextEmbedder

    e = TextEmbedder(mode="hash")
    assert e.dim == HASH_DIM
    a1 = e.encode("今天天气很好")
    a2 = e.encode("今天天气很好")
    b = e.encode("股票市场大跌")
    assert a1.shape == (HASH_DIM,)
    assert np.allclose(a1, a2)
    assert abs(float(np.linalg.norm(a1)) - 1.0) < 1e-5
    assert not np.allclose(a1, b)


def test_senses_shapes_finite():
    from voice.mind.senses import frame_to_tensor, log_mel

    mel = log_mel((np.random.randn(16000) * 0.1).astype(np.float32),
                  sr=16000, n_mels=64, frames=16)
    assert mel.shape == (64, 16)
    assert np.isfinite(mel).all()

    frame = (np.random.rand(120, 160, 3) * 255).astype(np.uint8)
    t = frame_to_tensor(frame, size=64)
    assert t.shape == (1, 3, 64, 64)
    assert np.isfinite(t).all() and t.max() <= 1.5


def test_format_state_fields():
    from voice.mind.mind import format_state

    snap = {"role": "world", "focus_cos": 0.9, "self_stability": 0.95,
            "pred_err": 0.012, "uncertainty": 0.3, "source_gate": 0.1}
    s = format_state(snap)
    assert "CIM内部快照" in s
    assert "外部输入" in s
    assert "gate=0.10" in s


def test_cim_source_emb_and_gate():
    import torch

    from cim.cim import CIM
    from cim.config import load_config

    cfg = load_config(os.path.join(ROOT, "configs", "tiny.yaml"))
    cfg.train.amp = False
    model = CIM(cfg)
    assert model.encoder.source_emb.num_embeddings == 2

    d = cfg.encoder.lang.embed_dim
    b = 2
    state = model.init_state(b, torch.device("cpu"))
    action = torch.zeros(b, cfg.world_model.action_dim)
    obs = {"lang": torch.randn(b, d), "lang_src": torch.tensor([[0], [1]])}
    out, state = model.step(obs, action, state)
    assert out["gate"].shape == (b,)
    g = out["gate"].detach()
    assert float(g.min()) >= 0.0 and float(g.max()) <= 1.0
    assert torch.isfinite(out["identity"])


def test_mind_chat_driven_learning():
    """对话驱动：每轮 observe 都触发学习，快照可读。"""
    from voice.config import load_config as load_voice
    from voice.mind.mind import Mind

    vcfg = load_voice(os.path.join(ROOT, "configs", "voice.yaml"))
    c = vcfg.cim
    c.config = "configs/tiny.yaml"
    c.embed = "hash"
    c.learn_on_turn = True
    c.save_every = 10 ** 9
    c.checkpoint = os.path.join(ROOT, "runs", "_nonexistent_test.pt")  # 不加载/不落盘

    m = Mind(c)
    m.load()
    assert m.loaded, m.error
    m.observe("你好", role="world")
    m.observe("你好呀，很高兴见到你", role="self")
    assert m.learns >= 1
    assert m.last_learn.get("applied") is True
    assert len(m.snapshots) >= 2
    assert "CIM内部快照" in m.describe_state()
