"""CIM 语音问答入口：麦克风 -> ASR -> LLM（无人设）-> TTS -> RVC -> 播放。

用法（在 CIM 根目录下）：
    python voice/voice_test.py                      # 语音壳（需 configs/voice.yaml ears.enable=true）
    python voice/voice_test.py --text "你好"         # 只跑一轮文本问答（无麦/无 Key 自检）
    python voice/voice_test.py --config configs/voice.yaml

输入文字回车即发送；Ctrl+C 退出。CIM 以 idle tick 自我运行，回复语音按其状态调制。
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/voice.yaml")
    ap.add_argument("--text", default=None, help="只跑一轮文本问答后退出")
    args = ap.parse_args()

    from voice.app.loop import VoiceEngine
    from voice.config import load_config

    cfg = load_config(args.config)
    engine = VoiceEngine(cfg, on_event=lambda k, m: print(f"[{k}] {m}"))
    engine.start()
    try:
        if args.text is not None:
            engine.respond(args.text, source="text")
            return 0
        print("输入文字回车发送；打开 ears.enable 后可直接说话。Ctrl+C 退出。")
        while True:
            try:
                line = input("> ").strip()
            except EOFError:
                break
            if line:
                engine.respond_async(line, source="text")
    except KeyboardInterrupt:
        pass
    finally:
        engine.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
