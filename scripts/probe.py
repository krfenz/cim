"""M4 行为指标探针。

不追求图灵测试，只看可测的行为指标：
- 注意瓶颈   : 工作空间容量硬上限 K=7
- 意外敏感   : α>0 时显著性随 pred_err 上升（正相关）
- 持续自模型 : 自预测 MSE 优于"常数预测"基线
- 反事实自洽 : 不同候选动作的反事实预测有区分度
- 自我指涉   : 衰减槽位跨步保留（意识流余弦相似度 > 0）

用法：
    python scripts/probe.py [--config configs/default.yaml] [--out runs/probe.json]
    python scripts/probe.py --mind                 # 对照：随机初值 vs 在线学习后的 CIM

``--mind`` 会读取 configs/voice.yaml 的 embed 档与 ``.cache/voice/cim_online.pt``，
对"随机初值"和"在线迭代学习后"两个模型各跑一遍上述指标，给出增量对照。
"""
import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import torch

from cim.cim import CIM
from cim.config import load_config
from cim.data.synthetic import SyntheticWorld


def _corr(a: torch.Tensor, b: torch.Tensor) -> float:
    a = a.flatten().float()
    b = b.flatten().float()
    a = a - a.mean()
    b = b - b.mean()
    denom = a.norm() * b.norm()
    if float(denom) < 1e-8:
        return 0.0
    return float((a @ b) / denom)


@torch.no_grad()
def probe_attention(model) -> dict:
    return {"capacity_K": int(model.workspace.capacity),
            "pass": int(model.workspace.capacity) == 7}


@torch.no_grad()
def probe_surprise(model, world, device, alpha=1.0) -> dict:
    model.salience.gain = alpha
    obs_seq = world.sample(2, 8, device).obs
    action = torch.zeros(2, 8, model.cfg.world_model.action_dim, device=device)
    outs, _ = model.rollout(obs_seq, action)
    pred_err = torch.stack([o["pred_err"].detach() for o in outs])
    sal = torch.stack([o["salience"].mean().detach() for o in outs])
    c = _corr(pred_err, sal)
    return {"alpha": alpha, "corr_pred_err_salience": round(c, 4), "pass": c > 0}


@torch.no_grad()
def probe_self_model(model, world, device) -> dict:
    obs_seq = world.sample(4, 8, device).obs
    action = torch.zeros(4, 8, model.cfg.world_model.action_dim, device=device)
    outs, _ = model.rollout(obs_seq, action)
    mse = torch.stack([(o["h_pred"] - o["h"]).pow(2).mean() for o in outs]).mean()
    hs = torch.stack([o["h"] for o in outs])
    baseline = (hs - hs.mean(dim=0, keepdim=True)).pow(2).mean()
    return {"self_pred_mse": round(float(mse), 4),
            "constant_baseline_mse": round(float(baseline), 4),
            "pass": bool(mse < baseline)}


@torch.no_grad()
def probe_counterfactual(model, world, device) -> dict:
    batch = world.sample(4, 1, device)
    obs = {m: batch.obs[m][:, 0] for m in batch.obs}
    tokens, _ = model.encoder(obs)
    h, z = model.world_model.init_state(4, device)
    h, z, _, _ = model.world_model.observe(tokens.mean(1), batch.action[:, 0], h, z)
    preds = []
    for k in range(model.cfg.world_model.action_dim):
        a = torch.zeros(4, model.cfg.world_model.action_dim, device=device)
        a[:, k] = 1.0
        preds.append(model.world_model.counterfactual_obs(h, z, a))
    preds = torch.stack(preds)                       # (A,B,D)
    pairwise = torch.cdist(preds, preds).mean()
    return {"cf_pairwise_dist": round(float(pairwise), 4), "pass": bool(pairwise > 1e-4)}


@torch.no_grad()
def probe_self_reference(model, world, device) -> dict:
    obs_seq = world.sample(2, 8, device).obs
    action = torch.zeros(2, 8, model.cfg.world_model.action_dim, device=device)
    outs, _ = model.rollout(obs_seq, action)
    slots = torch.stack([o["slots"] for o in outs])  # (T,B,K,D)
    a = slots[1:].flatten(1)
    b = slots[:-1].flatten(1)
    cos = torch.nn.functional.cosine_similarity(a, b, dim=-1).mean()
    return {"slot_cosine_across_steps": round(float(cos), 4), "pass": float(cos) > 0.0}


@torch.no_grad()
def probe_source_separation(model, cfg, device) -> dict:
    """因果分离：gate 能否按来源 role（world/self）区分“变化是谁引起的”。

    报 ``separation``（self 均值 - world 均值，>0 即学到边界）与 0.5 阈值下的准确率。
    """
    b, t = 8, 12
    d = cfg.encoder.lang.embed_dim
    roles = torch.randint(0, 2, (b, t), device=device)       # 0=world 1=self
    state = model.init_state(b, device)
    action = torch.zeros(b, model.cfg.world_model.action_dim, device=device)
    correct = n = 0
    gs, gw = [], []
    for i in range(t):
        obs = {"lang": torch.randn(b, d, device=device), "lang_src": roles[:, i:i + 1]}
        out, state = model.step(obs, action, state)
        g = out["gate"]
        correct += int(((g > 0.5).long() == roles[:, i]).sum())
        n += b
        gs.append(g[roles[:, i] == 1])
        gw.append(g[roles[:, i] == 0])
    acc = correct / max(1, n)
    sep = (float(torch.cat(gs).mean()) - float(torch.cat(gw).mean())) if gs and gw else 0.0
    return {"separation": round(sep, 4), "gate_acc": round(acc, 4), "pass": sep > 0.02}


@torch.no_grad()
def probe_self_identity(model, cfg, device) -> dict:
    """身份一致性：h_self 相邻 tick 余弦（越高越稳）。"""
    b, t = 4, 12
    d = cfg.encoder.lang.embed_dim
    state = model.init_state(b, device)
    action = torch.zeros(b, model.cfg.world_model.action_dim, device=device)
    hs = []
    for _ in range(t):
        out, state = model.step({"lang": torch.randn(b, d, device=device)}, action, state)
        hs.append(state.h_self)
    hs = torch.stack(hs)                                     # (T,B,h)
    cos = torch.nn.functional.cosine_similarity(hs[1:], hs[:-1], dim=-1).mean()
    return {"h_self_temporal_cos": round(float(cos), 4), "pass": float(cos) > 0.5}


def run_probes_on(model, cfg, device) -> dict:
    world = SyntheticWorld(cfg)
    return {
        "attention_bottleneck": probe_attention(model),
        "surprise_sensitivity": probe_surprise(model, world, device),
        "persistent_self_model": probe_self_model(model, world, device),
        "counterfactual_consistency": probe_counterfactual(model, world, device),
        "self_reference": probe_self_reference(model, world, device),
        "source_separation": probe_source_separation(model, cfg, device),
        "self_identity": probe_self_identity(model, cfg, device),
    }


def run_probes(cfg, device) -> dict:
    """对一份（新构建的）CIM 跑全部行为指标。"""
    return run_probes_on(CIM(cfg).to(device), cfg, device)


def _print_report(report: dict) -> None:
    for name, res in report.items():
        flag = "PASS" if res.get("pass") else "----"
        print(f"[{flag}] {name}: {res}")


def _mind_cfg_and_ckpt(args):
    """按 voice.yaml 的 embed 档构建 CIM 配置，并给出在线权重路径。"""
    from voice.config import load_config as load_voice
    from voice.mind.embedder import BGE_DIM, HASH_DIM

    vcfg = load_voice(str(ROOT / "configs" / "voice.yaml"))
    cfg = load_config(str(ROOT / vcfg.cim.config))
    cfg.encoder.lang.embed_dim = BGE_DIM if vcfg.cim.embed == "bge" else HASH_DIM
    cfg.learning.policy = vcfg.cim.policy                    # 与运行时一致
    cfg.workspace.pred_err_gain = float(vcfg.cim.pred_err_gain)
    cfg.train.amp = False
    ckpt = Path(args.ckpt) if args.ckpt else (ROOT / ".cache" / "voice" / "cim_online.pt")
    return cfg, ckpt, vcfg.cim.embed


def _probe_mind(args) -> int:
    """对照：随机初值 vs 在线迭代学习后的 CIM。"""
    cfg, ckpt, embed = _mind_cfg_and_ckpt(args)
    device = "cuda" if (cfg.train.device.startswith("cuda") and torch.cuda.is_available()) else "cpu"
    torch.manual_seed(cfg.train.seed)

    print(f"embed={embed} ckpt={ckpt}")
    base = run_probes(cfg, device)
    print("— 随机初值 —")
    _print_report(base)

    if not ckpt.exists():
        print(f"未找到在线权重 {ckpt}，只跑随机初值。先运行 scripts/mind_learn.py 生成。")
        return 0

    sd = torch.load(str(ckpt), map_location=device)
    model = CIM(cfg).to(device)
    model.load_state_dict(sd.get("model", sd), strict=False)
    learned = run_probes_on(model, cfg, device)
    print(f"— 在线学习后（tick={sd.get('tick')} updates={sd.get('updates')}）—")
    _print_report(learned)

    print("— 增量（后 - 前）—")
    for name in base:
        b, l = base[name], learned[name]
        for key in b:
            if isinstance(b[key], (int, float)) and not isinstance(b[key], bool):
                print(f"  {name}.{key}: {b[key]} -> {l[key]} (Δ{round(l[key] - b[key], 4)})")

    out = Path(args.out) if args.out else (ROOT / "runs" / "probe_mind.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"random": base, "learned": learned, "ckpt": str(ckpt)},
                              ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"结果已写入 {out}")
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--out", default="")
    ap.add_argument("--mind", action="store_true",
                    help="对照随机初值与在线学习后的 CIM（读 voice.yaml + 在线权重）")
    ap.add_argument("--ckpt", default="", help="在线权重路径（默认 .cache/voice/cim_online.pt）")
    args = ap.parse_args()

    if args.mind:
        return _probe_mind(args)

    cfg = load_config(str(ROOT / args.config))
    cfg.train.amp = False
    device = "cuda" if (cfg.train.device.startswith("cuda") and torch.cuda.is_available()) else "cpu"
    torch.manual_seed(cfg.train.seed)

    report = run_probes(cfg, device)
    _print_report(report)

    out = Path(args.out) if args.out else (ROOT / "runs" / "probe.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"结果已写入 {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
