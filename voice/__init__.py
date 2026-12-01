"""voice —— CIM 的语音壳（非直播、非游戏）。

耳朵（麦克风 + VAD + ASR）→ LLM 朴素问答（**无人设提示词**）→ 嘴巴（edge-tts → RVC → 播放）。
CIM 心智核心以 idle tick 自我运行，其 pred_err / uncertainty 经 ``voice.mind.expression``
调制成语音表现（语速 / 音调 / 音量）。

入口：``python voice/control.py``（总控）与 ``python voice/voice_test.py``（语音问答）。
"""
