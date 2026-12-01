"""冒烟测试：随机数据走完 L1-L4 的 forward/backward，验证不崩、梯度有限。

用法：python scripts/smoke.py [--config configs/default.yaml]
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

from cim.cim import CIM
from cim.config import load_config
from cim.data.synthetic import SyntheticWorld
from cim.losses import total_loss


def count_params(module):
    return sum(p.numel() for p in module.parameters())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    args = ap.parse_args()

    cfg = load_config(args.config)
    device = cfg.train.device if torch.cuda.is_available() else "cpu"
    torch.manual_seed(cfg.train.seed)

    model = CIM(cfg).to(device)
    world = SyntheticWorld(cfg)
    batch = world.sample(cfg.train.batch, cfg.train.seq_len, device)

    parts = model.compute_losses(batch.obs, batch.action, batch.reward, batch.cont)
    loss = total_loss(parts, cfg)
    loss.backward()

    grads_finite = all(
        torch.isfinite(p.grad).all().item() for p in model.parameters() if p.grad is not None
    )
    print("device:", device)
    print("params total:", count_params(model))
    print("params L3 workspace:", count_params(model.workspace), "(应为 0)")
    print("loss:", round(loss.item(), 4))
    for k, v in parts.items():
        print(f"  {k}: {v.item():.4f}")
    print("grads finite:", grads_finite)
    assert grads_finite, "存在非有限梯度"
    assert count_params(model.workspace) == 0, "L3 应为零可训参数"
    print("smoke ok")


if __name__ == "__main__":
    main()
