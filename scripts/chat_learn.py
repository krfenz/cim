"""对话驱动的自我学习观测：用「用户→助手」多轮对话推动 CIM 在线学习，看 recon 是否下降。

与 mind_learn.py 不同：这里按**真实对话结构**喂（user 轮=world，assistant 轮=self），
每轮触发一次在线更新（configs/voice.yaml 的 cim.learn_on_turn），验证「聊天推动学习」。

用法：
    python scripts/chat_learn.py --rounds 10
    python scripts/chat_learn.py --rounds 10 --out runs/chat_learn.jsonl
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

#: 多轮对话语料（user, assistant）
DIALOGUE = [
    ("你好，最近怎么样？", "我很好，谢谢关心。你今天想聊点什么？"),
    ("我们聊聊爬山吧。", "爬山不错，能锻炼身体也能看风景。你想去哪座山？"),
    ("我想去黄山看日出。", "黄山日出很有名，记得早点出发，山上温差大要带外套。"),
    ("你记得我喜欢什么运动吗？", "你刚提到喜欢爬山，看来你偏爱户外运动。"),
    ("对，我还喜欢跑步。", "跑步和爬山都是很好的有氧运动，能坚持很厉害。"),
    ("你觉得我应该注意什么？", "注意循序渐进，跑前热身，爬完山要拉伸放松。"),
    ("谢谢你，你真贴心。", "不客气，能帮到你我很开心。"),
    ("今天就聊到这里吧。", "好的，随时欢迎再来聊，祝你运动愉快。"),
]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/voice.yaml")
    ap.add_argument("--rounds", type=int, default=10)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    from voice.config import load_config
    from voice.mind.mind import Mind

    cfg = load_config(args.config)
    mind = Mind(cfg.cim)
    mind.load()
    if mind.error or not mind.loaded:
        print(f"Mind 加载失败：{mind.error}")
        return 1

    print(f"embed={mind.embed_mode} learn_on_turn={cfg.cim.learn_on_turn} "
          f"scope={cfg.cim.online_scope} lr={cfg.cim.online_lr}")
    records = []
    for r in range(args.rounds):
        for turn, (user, assistant) in enumerate(DIALOGUE):
            mind.observe(user, role="world")
            mind.observe(assistant, role="self")      # 助手轮 -> 触发一次学习
            ll = mind.last_learn or {}
            records.append({"round": r + 1, "turn": turn + 1, "tick": mind.tick,
                            "recon": round(mind.recon, 5), "pred_err": round(mind.pred_err, 5),
                            "learns": mind.learns, "applied": bool(ll.get("applied"))})
        if (r + 1) % max(1, args.rounds // 5) == 0:
            print(f"  round {r + 1:>3}  learns={mind.learns:>4} recon={mind.recon:.5f} "
                  f"pred_err={mind.pred_err:.4f} rollback={mind.rollbacks}")

    mind.save()
    out = Path(args.out) if args.out else (ROOT / "runs" / "chat_learn.jsonl")
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    vals = [x["recon"] for x in records if x["recon"] > 0]
    if len(vals) >= 4:
        n = max(1, len(vals) // 5)
        first = sum(vals[:n]) / n
        last = sum(vals[-n:]) / n
        print(f"— 对话学习趋势 — recon {first:.5f} -> {last:.5f} "
              f"({'↓ 在学' if last < first else '↑'})；learns={mind.learns} rollbacks={mind.rollbacks}")
    print(f"结果已写入 {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
