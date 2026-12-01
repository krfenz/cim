"""嘴巴：edge-tts 合成 + pygame 播放（无需 API Key）。

移植自 bink/voice.py，去掉 ``common`` 依赖，缓存落工作区 ``.cache/voice``。
"""
from __future__ import annotations

import asyncio
import hashlib
from pathlib import Path

from ..config import ROOT, ShellConfig, cache_dir

#: 常用音色（更多可用 `edge-tts --list-voices` 查看）
VOICES = {
    "晓晓-女-温柔": "zh-CN-XiaoxiaoNeural",
    "云希-男-阳光": "zh-CN-YunxiNeural",
    "云健-男-沉稳": "zh-CN-YunjianNeural",
    "晓伊-女-活泼": "zh-CN-XiaoyiNeural",
    "七海-日-女": "ja-JP-NanamiNeural",
    "Aria-英-女": "en-US-AriaNeural",
}

DEFAULT_VOICE = "zh-CN-XiaoxiaoNeural"


async def _synth(text: str, voice: str, rate: str, volume: str, pitch: str, out: Path) -> None:
    import edge_tts

    communicate = edge_tts.Communicate(text, voice, rate=rate, volume=volume, pitch=pitch)
    await communicate.save(str(out))


def synthesize(text: str, voice: str = DEFAULT_VOICE, out_path: str | Path | None = None,
               rate: str = "+0%", volume: str = "+0%", pitch: str = "+0Hz",
               cache: Path | None = None, timeout: float = 60.0) -> Path:
    """把文字合成为 mp3，返回路径；同句同参数命中缓存则直接复用。"""
    text = (text or "").strip()
    if not text:
        raise ValueError("合成文本为空")
    if out_path is None:
        digest = hashlib.md5(f"{voice}|{rate}|{volume}|{pitch}|{text}".encode("utf-8")).hexdigest()[:12]
        base = cache or (ROOT / ".cache" / "voice")
        base.mkdir(parents=True, exist_ok=True)
        out_path = base / f"tts-{digest}.mp3"
    out_path = Path(out_path)
    if out_path.exists() and out_path.stat().st_size > 0:
        return out_path
    asyncio.run(asyncio.wait_for(
        _synth(text, voice, rate, volume, pitch, out_path), timeout=timeout))
    return out_path


def play(path: str | Path) -> None:
    """用 pygame 播放音频（阻塞至结束）。"""
    import pygame

    pygame.mixer.init()
    pygame.mixer.music.load(str(path))
    pygame.mixer.music.play()
    while pygame.mixer.music.get_busy():
        pygame.time.Clock().tick(10)
    pygame.mixer.music.unload()


def synth_with_config(cfg: ShellConfig, text: str, style=None) -> Path:
    """按配置（可选叠加 VoiceStyle）合成。"""
    rate = cfg.voice.rate
    volume = cfg.voice.volume
    pitch = cfg.voice.pitch
    if style is not None:
        rate, volume, pitch = style.rate, style.volume, style.pitch
    return synthesize(text, voice=cfg.voice.voice, rate=rate, volume=volume, pitch=pitch,
                      cache=cache_dir(cfg))


def speak(text: str, voice: str = DEFAULT_VOICE) -> Path:
    path = synthesize(text, voice=voice)
    play(path)
    return path
