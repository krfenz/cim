"""语音壳冒烟：配置 / 表现映射 /（可选）语音合成 /（可选）CIM idle tick /（可选）RVC。

用法：
    python scripts/voice_smoke.py
    python scripts/voice_smoke.py --voice        # 额外测 edge-tts 合成（联网）
    python scripts/voice_smoke.py --mind         # 额外测 CIM idle tick（torch）
    python scripts/voice_smoke.py --rvc          # 额外测 RVC 运行时可用性
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/voice.yaml")
    ap.add_argument("--voice", action="store_true")
    ap.add_argument("--mind", action="store_true")
    ap.add_argument("--rvc", action="store_true")
    args = ap.parse_args()

    from voice.config import load_config

    cfg = load_config(args.config)
    print(f"[ok] 配置加载：llm={cfg.llm.model} voice={cfg.voice.voice} "
          f"rvc={cfg.rvc.enable} ears={cfg.ears.enable}")

    from voice.mind.expression import ExpressionController

    ec = ExpressionController()
    for pe, unc in ((0.0, 0.0), (1.5, 0.1), (0.2, 0.9)):
        s = ec.style(pe, unc)
        print(f"[ok] style(pred_err={pe}, unc={unc}) -> {s.to_dict()}")

    if args.voice:
        from voice.io import voice

        path = voice.synthesize("语音壳冒烟测试。", voice=cfg.voice.voice,
                                cache=ROOT / ".cache" / "voice")
        print(f"[ok] 语音合成：{path} ({path.stat().st_size} bytes)")

    if args.rvc:
        from voice.io import rvc

        print(f"[ok] RVC 运行时可用：{rvc.available(cfg.rvc.root)} root={cfg.rvc.root}")

    if args.mind:
        import time

        from voice.mind.mind import Mind

        mind = Mind(cfg.cim)
        mind.start()
        for _ in range(30):
            if mind.loaded or mind.error:
                break
            time.sleep(0.2)
        time.sleep(0.5)
        print(f"[ok] CIM：{mind.snapshot()}")
        mind.stop()

    print("voice smoke ok")


if __name__ == "__main__":
    main()
