"""耳朵：麦克风采集 + VAD 切句 + ASR 转写 -> 回调。

移植自 bink/ears.py，去掉 bink-data 依赖（ASR 通过 ``transcribe`` 注入）。
默认 ``NullAudioSource``（无麦克风也能安全构建）；真实麦克风用 ``PyAudioSource``。
"""
from __future__ import annotations

import threading
import time
from abc import ABC, abstractmethod
from typing import Callable

import numpy as np


class BaseAudioSource(ABC):
    sample_rate: int = 16000
    channels: int = 1

    def open(self) -> None:
        return None

    @abstractmethod
    def read(self, timeout: float = 1.0) -> np.ndarray | None:
        raise NotImplementedError

    def close(self) -> None:
        return None


class NullAudioSource(BaseAudioSource):
    def read(self, timeout: float = 1.0) -> np.ndarray | None:
        time.sleep(0.05)
        return None


class PyAudioSource(BaseAudioSource):
    """PyAudio 麦克风源。device: 空=默认；数字=索引；其它=名称片段。"""

    def __init__(self, sample_rate: int = 16000, channels: int = 1, chunk_ms: int = 30,
                 device: str = ""):
        self.sample_rate = sample_rate
        self.channels = channels
        self.chunk_ms = chunk_ms
        self.device = device
        self._pa = None
        self._stream = None
        self._rate = sample_rate
        self._channels = channels
        self._frames = 0

    def _resolve_device(self, pa) -> int | None:
        if self.device == "" or self.device is None:
            return None
        if str(self.device).isdigit():
            idx = int(self.device)
            try:
                if idx < pa.get_device_count():
                    return idx
            except Exception:
                pass
            return None
        needle = str(self.device).lower()
        for i in range(pa.get_device_count()):
            d = pa.get_device_info_by_index(i)
            if d.get("maxInputChannels", 0) > 0 and needle in d.get("name", "").lower():
                return i
        return None

    def open(self) -> None:
        import pyaudio  # type: ignore

        self._pa = pyaudio.PyAudio()
        idx = self._resolve_device(self._pa)
        try:
            info = (self._pa.get_device_info_by_index(idx) if idx is not None
                    else self._pa.get_default_input_device_info())
        except Exception:  # noqa: BLE001
            info = None
        self._rate = int(info["defaultSampleRate"]) if info else self.sample_rate
        if self._rate <= 0:
            self._rate = self.sample_rate
        self._channels = self.channels
        if info:
            self._channels = max(1, min(int(info.get("maxInputChannels", 1)), self.channels))
        self._frames = max(1, int(self._rate * self.chunk_ms / 1000))
        kwargs = dict(format=pyaudio.paFloat32, channels=self._channels, rate=self._rate,
                      input=True, frames_per_buffer=self._frames)
        if idx is not None:
            kwargs["input_device_index"] = idx
        self._stream = self._pa.open(**kwargs)

    def _resample(self, audio: np.ndarray) -> np.ndarray:
        n_out = int(len(audio) * self.sample_rate / self._rate)
        if n_out <= 1:
            return audio
        x = np.linspace(0, len(audio) - 1, n_out)
        return np.interp(x, np.arange(len(audio)), audio).astype(np.float32)

    def read(self, timeout: float = 1.0) -> np.ndarray | None:
        if self._stream is None:
            return None
        try:
            data = self._stream.read(self._frames, exception_on_overflow=False)
        except Exception:  # noqa: BLE001
            return None
        audio = np.frombuffer(data, dtype=np.float32)
        if self._channels > 1:
            audio = audio.reshape(-1, self._channels).mean(axis=1)
        if self._rate != self.sample_rate:
            audio = self._resample(audio)
        return audio

    def close(self) -> None:
        try:
            if self._stream is not None:
                self._stream.stop_stream()
                self._stream.close()
        except Exception:
            pass
        try:
            if self._pa is not None:
                self._pa.terminate()
        except Exception:
            pass
        self._stream = None
        self._pa = None


class BaseVAD(ABC):
    @abstractmethod
    def is_speech(self, chunk: np.ndarray) -> bool:
        raise NotImplementedError


class EnergyVAD(BaseVAD):
    def __init__(self, threshold: float = 0.01):
        self.threshold = threshold

    def is_speech(self, chunk: np.ndarray) -> bool:
        if chunk is None or chunk.size == 0:
            return False
        return float(np.sqrt(np.mean(chunk ** 2))) >= self.threshold


class WebRTCVAD(BaseVAD):
    def __init__(self, sample_rate: int = 16000, aggressiveness: int = 2):
        self.sample_rate = sample_rate
        self.aggressiveness = aggressiveness
        self._vad = None
        self._fallback = EnergyVAD()

    def _load(self):
        if self._vad is None:
            try:
                import webrtcvad  # type: ignore

                self._vad = webrtcvad.Vad(self.aggressiveness)
            except Exception:  # noqa: BLE001
                self._vad = False
        return self._vad

    def is_speech(self, chunk: np.ndarray) -> bool:
        vad = self._load()
        if not vad:
            return self._fallback.is_speech(chunk)
        pcm = (np.clip(chunk, -1, 1) * 32767).astype(np.int16).tobytes()
        try:
            return vad.is_speech(pcm, self.sample_rate)
        except Exception:  # noqa: BLE001
            return self._fallback.is_speech(chunk)


class Ears:
    """采集 -> VAD 切句 -> ASR 转写 -> 回调。"""

    def __init__(self, source: BaseAudioSource, vad: BaseVAD,
                 transcribe: Callable[[np.ndarray], str],
                 on_transcript: Callable[[str], None],
                 sample_rate: int = 16000, silence_ms: int = 700,
                 max_utterance_s: float = 15.0, min_speech_ms: int = 250,
                 on_audio: Callable[[np.ndarray], None] | None = None):
        self.source = source
        self.vad = vad
        self.transcribe = transcribe
        self.on_transcript = on_transcript
        self.on_audio = on_audio
        self.sample_rate = sample_rate
        self.silence_ms = silence_ms
        self.max_utterance_s = max_utterance_s
        self.min_speech_ms = min_speech_ms
        self._stop = threading.Event()
        self._stop.set()
        self._thread: threading.Thread | None = None
        self.status = "未启动"

    @property
    def running(self) -> bool:
        return not self._stop.is_set()

    def start(self) -> None:
        if not self._stop.is_set():
            return
        self._stop.clear()
        self.source.open()
        self._thread = threading.Thread(target=self._loop, daemon=True, name="EarsThread")
        self._thread.start()
        self.status = "监听中"

    def stop(self) -> None:
        if self._stop.is_set():
            return
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        try:
            self.source.close()
        except Exception:
            pass
        self.status = "已停止"

    def _loop(self) -> None:
        chunk_ms = 30
        frames_per_silence = max(1, int(self.silence_ms / chunk_ms))
        min_speech_chunks = max(1, int(self.min_speech_ms / chunk_ms))
        max_chunks = max(1, int(self.max_utterance_s * 1000 / chunk_ms))
        buffer: list[np.ndarray] = []
        speech_chunks = silence_chunks = 0
        in_speech = False
        while not self._stop.is_set():
            chunk = self.source.read()
            if chunk is None:
                continue
            speaking = self.vad.is_speech(chunk)
            if speaking:
                if not in_speech:
                    in_speech, buffer, speech_chunks = True, [], 0
                buffer.append(chunk)
                speech_chunks += 1
                silence_chunks = 0
                if len(buffer) >= max_chunks:
                    self._finalize(buffer, speech_chunks, min_speech_chunks)
                    in_speech, buffer, speech_chunks, silence_chunks = False, [], 0, 0
            elif in_speech:
                buffer.append(chunk)
                silence_chunks += 1
                if silence_chunks >= frames_per_silence or len(buffer) >= max_chunks:
                    self._finalize(buffer, speech_chunks, min_speech_chunks)
                    in_speech, buffer, speech_chunks, silence_chunks = False, [], 0, 0

    def _finalize(self, buffer, speech_chunks, min_speech_chunks) -> None:
        if speech_chunks < min_speech_chunks or not buffer:
            return
        try:
            audio = np.concatenate(buffer)
            if self.on_audio is not None:          # 语音片段 -> CIM audio 模态
                try:
                    self.on_audio(audio)
                except Exception:
                    pass
            text = (self.transcribe(audio) or "").strip()
        except Exception as e:  # noqa: BLE001
            print(f"[耳朵] 识别失败：{e}")
            return
        if text:
            try:
                self.on_transcript(text)
            except Exception:
                pass


def build_ears(cfg, on_transcript: Callable[[str], None],
               on_audio: Callable[[np.ndarray], None] | None = None) -> Ears:
    """按配置组装耳朵：PyAudio + VAD + faster-whisper 转写。"""
    source = PyAudioSource(sample_rate=cfg.ears.sample_rate, device=cfg.ears.device)
    vad: BaseVAD = (WebRTCVAD(sample_rate=cfg.ears.sample_rate)
                    if cfg.ears.vad == "webrtc" else EnergyVAD(cfg.ears.threshold))

    whisper = None
    if cfg.asr.enable:
        from .asr import LocalWhisper

        whisper = LocalWhisper(model=cfg.asr.model, device=cfg.asr.device,
                               compute_type=cfg.asr.compute_type, language=cfg.asr.language,
                               download_root=cfg.asr.download_root, beam_size=cfg.asr.beam_size)

    def transcribe(audio: np.ndarray) -> str:
        if whisper is None:
            return ""
        import tempfile

        import soundfile as sf

        from ..config import cache_dir

        path = cache_dir(cfg) / f"ears-{int(time.time() * 1000)}.wav"
        sf.write(str(path), audio, cfg.ears.sample_rate)
        try:
            return whisper.transcribe(str(path))
        finally:
            try:
                path.unlink()
            except Exception:
                pass

    return Ears(source=source, vad=vad, transcribe=transcribe, on_transcript=on_transcript,
                sample_rate=cfg.ears.sample_rate, silence_ms=cfg.ears.silence_ms,
                max_utterance_s=cfg.ears.max_utterance_s, min_speech_ms=cfg.ears.min_speech_ms,
                on_audio=(on_audio if getattr(cfg.ears, "emit_audio", False) else None))
