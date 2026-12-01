"""表现层调制：CIM 心智状态 -> 语音风格（VoiceStyle）。

本轮只使用两个**可解释**信号（CIM 尚未在真实数据上训练，intent 无语义，暂作占位）：

* ``pred_err``    L4 自预测误差（标量）  -> 惊讶度：高 -> 语速/音调/音量升高
* ``uncertainty`` L4 元认知不确定性      -> 迟疑：高 -> 语速/音调降低

映射结果直接喂给 edge-tts 的 rate/volume/pitch，并给出 emotion 标签（供后续 RVC / 文本用）。
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class VoiceStyle:
    rate: str = "+0%"
    volume: str = "+0%"
    pitch: str = "+0Hz"
    emotion: str = "neutral"
    pred_err: float = 0.0
    uncertainty: float = 0.0

    def to_dict(self) -> dict:
        return {"rate": self.rate, "volume": self.volume, "pitch": self.pitch,
                "emotion": self.emotion, "pred_err": round(self.pred_err, 4),
                "uncertainty": round(self.uncertainty, 4)}


def _clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


class ExpressionController:
    """把 CIM 状态 + mood 映射成语音表现。"""

    def __init__(self, surprise_gain: float = 1.0):
        self.surprise_gain = surprise_gain

    def style(self, pred_err: float = 0.0, uncertainty: float = 0.0) -> VoiceStyle:
        # 惊讶度：squash 到 [0,1]（pred_err 是 MSE，量纲不定，用 1-exp(-x) 压）
        import math

        surprise = 1.0 - math.exp(-max(0.0, pred_err) * self.surprise_gain)
        hesitation = _clamp(uncertainty, 0.0, 1.0)

        rate = 25.0 * surprise - 15.0 * hesitation
        pitch = 40.0 * surprise - 12.0 * hesitation
        volume = 10.0 * surprise

        if surprise > 0.6:
            emotion = "surprised"
        elif hesitation > 0.6:
            emotion = "hesitant"
        else:
            emotion = "neutral"

        return VoiceStyle(
            rate=f"{_clamp(rate, -40, 60):+.0f}%",
            pitch=f"{_clamp(pitch, -40, 60):+.0f}Hz",
            volume=f"{_clamp(volume, -40, 40):+.0f}%",
            emotion=emotion, pred_err=pred_err, uncertainty=uncertainty,
        )
