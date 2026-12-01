"""在线迭代学习观测台：固定语料反复喂 Mind，看 loss / pred_err 是否随更新下降。

CIM 不训练；这里只**观测**在线自监督更新的效果：
- 用固定中文语料反复 ``mind.observe``，每步记录 pred_err 与在线损失到 runs/mind_learn.jsonl。
- 打印首/尾窗口对照，判断"是否看得出来在学"（loss / pred_err 下降）。
- 更新范围与回滚保护见 configs/voice.yaml 的 ``cim.online_scope`` / ``cim.online_guard``。

用法：
    python scripts/mind_learn.py --rounds 30
    python scripts/mind_learn.py --rounds 30 --out runs/mind_learn.jsonl
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

#: 固定语料（短句，覆盖日常话题；只用于观测在线学习趋势）
CORPUS = [
    "今天天气很好，适合出门散步。",
    "我喜欢在安静的午后读一本书。",
    "股票市场今天波动很大。",
    "深度学习模型需要大量数据。",
    "窗外的树叶被风吹得沙沙作响。",
    "他正在厨房里准备晚饭。",
    "人工智能正在改变我们的生活方式。",
    "这条街道两旁种满了梧桐树。",
    "我有点累了，想早点休息。",
    "音乐让人放松，也能唤起回忆。",
    "明天的会议改到了上午十点。",
    "孩子在公园里快乐地奔跑。",
]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/voice.yaml")
    ap.add_argument("--rounds", type=int, default=30)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    from voice.config import load_config
    from voice.mind.mind import Mind

    cfg = load_config(args.config)
    mind = Mind(cfg.cim)
    mind.load()                                  # 同步加载，不启动心跳
    if mind.error or not mind.loaded:
        print(f"Mind 加载失败：{mind.error}")
        return 1

    print(f"embed={mind.embed_mode} scope={cfg.cim.online_scope} "
          f"update_every={cfg.cim.update_every} lr={cfg.cim.online_lr} "
          f"guard={cfg.cim.online_guard}")
    for r in range(args.rounds):
        for i, text in enumerate(CORPUS):
            role = "world" if i % 2 == 0 else "self"    # 交替来源，供因果分离头学习
            mind.observe(text, role=role)
        if (r + 1) % max(1, args.rounds // 5) == 0:
            tr = mind.trend()
            print(f"  round {r + 1:>3}  tick={mind.tick:>4} upd={mind.updates:>3} "
                  f"rollback={mind.rollbacks:>3} recon={mind.recon:.4f} "
                  f"rew={mind.reward_loss:.4f} pred_err={mind.pred_err:.4f}")

    mind.save()
    snap = mind.snapshot()
    tr = snap["trend"]

    out = Path(args.out) if args.out else (ROOT / "runs" / "mind_learn.jsonl")
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for rec in mind.hist:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    summary = {"embed": snap["embed"], "ticks": snap["tick"], "updates": snap["updates"],
               "rollbacks": snap["rollbacks"], "trend": tr, "jsonl": str(out)}
    (out.parent / "mind_learn.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print("— 趋势（首窗口 -> 尾窗口）—")
    if tr:
        print(f"  recon   : {tr['recon_first']} -> {tr['recon_last']} "
              f"({'↓' if tr['recon_down'] else '↑'})")
        print(f"  reward  : {tr['reward_first']} -> {tr['reward_last']} "
              f"({'↓' if tr['reward_down'] else '↑'})")
        print(f"  pred_err: {tr['pred_err_first']} -> {tr['pred_err_last']} "
              f"({'↓' if tr['pred_err_down'] else '↑'})")
        print(f"  loss    : {tr['loss_first']} -> {tr['loss_last']} "
              f"({'↓' if tr['loss_down'] else '↑'})")
    else:
        print("  样本太少，无法给出趋势")
    print(f"  updates={snap['updates']} rollbacks={snap['rollbacks']}")
    print(f"结果已写入 {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
