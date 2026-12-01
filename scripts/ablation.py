"""M2 消融台：遍历 ``learning.*`` 档位，记录损失 / 参数量，结果落 ``runs/``。

用法：
    python scripts/ablation.py --steps 5 --config configs/tiny.yaml
    python scripts/ablation.py --steps 20 --out runs/ablation.json

说明：CCA / ES / MCTS 为**无梯度或仅接口**机制；本脚本验证它们能与其他档位自由组合、
跑通前向/反向，并给出损失对照。ES 显著性在每步用进化策略独立优化。
"""
import argparse
import copy
import itertools
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import torch

from cim.cim import CIM
from cim.config import load_config
from cim.data.synthetic import SyntheticWorld
from cim.learning.es import EvolutionStrategy
from cim.learning.salience import ESSalience
from cim.losses import total_loss

GRID = {
    "projection": ["grad", "cca"],
    "align": ["contrastive", "cca"],
    "salience": ["manual", "es"],
    "policy": ["interface_only", "es", "mcts"],
}


def _trainable(model):
    return [p for p in model.parameters() if p.requires_grad]


def _es_step(model, probe, es):
    cands, eps = es.ask()
    rewards = []
    for params, _ in cands:
        model.salience.set_es_vector(params)
        with torch.no_grad():
            parts = model.compute_losses(probe.obs, probe.action, probe.reward, probe.cont)
            rewards.append(-float(parts["wm"] + parts["align"]))
    es.tell(eps, rewards)
    model.salience.set_es_vector(es.theta)


def run_one(base_cfg, combo, steps, device):
    cfg = copy.deepcopy(base_cfg)
    cfg.train.amp = False
    for k, v in combo.items():
        setattr(cfg.learning, k, v)

    torch.manual_seed(cfg.train.seed)
    model = CIM(cfg).to(device)
    world = SyntheticWorld(cfg)
    probe = world.sample(cfg.train.batch, cfg.train.seq_len, device)
    opt = torch.optim.Adam(_trainable(model), lr=cfg.train.lr)
    es = EvolutionStrategy(model.salience.es_dim, seed=cfg.train.seed) \
        if isinstance(model.salience, ESSalience) else None

    last = {}
    for _ in range(steps):
        batch = world.sample(cfg.train.batch, cfg.train.seq_len, device)
        if cfg.learning.projection == "cca":
            model.fit_nograd(batch.obs)
        parts = model.compute_losses(batch.obs, batch.action, batch.reward, batch.cont)
        loss = total_loss(parts, cfg)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(_trainable(model), 1.0)
        opt.step()
        if es is not None:
            _es_step(model, probe, es)
        last = {k: round(v.item(), 4) for k, v in parts.items()}

    return {
        "combo": combo,
        "loss": last,
        "total": round(sum(last.values()), 4),
        "params": sum(p.numel() for p in model.parameters()),
        "trainable": sum(p.numel() for p in _trainable(model)),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/tiny.yaml")
    ap.add_argument("--steps", type=int, default=5)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    base = load_config(str(ROOT / args.config))
    device = "cuda" if (base.train.device.startswith("cuda") and torch.cuda.is_available()) else "cpu"

    keys = list(GRID)
    combos = [dict(zip(keys, vals)) for vals in itertools.product(*(GRID[k] for k in keys))]
    results = []
    for i, combo in enumerate(combos, 1):
        t0 = time.time()
        row = run_one(base, combo, args.steps, device)
        row["sec"] = round(time.time() - t0, 2)
        results.append(row)
        tag = "/".join(f"{k[:3]}={v}" for k, v in combo.items())
        print(f"[{i}/{len(combos)}] {tag} total={row['total']} ({row['sec']}s)")

    out = Path(args.out) if args.out else (ROOT / "runs" / f"ablation_{int(time.time())}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"结果已写入 {out}")


if __name__ == "__main__":
    main()
