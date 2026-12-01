"""ASR 后端：本地 faster-whisper（离线，零 Key）。

移植自 bink/pipeline/asr/local_whisper.py，去掉 bink-data/typeguard 依赖。
模型首次使用会从 HuggingFace 下载（默认走镜像，落工作区缓存）。
"""
from __future__ import annotations

import os
from pathlib import Path

from ..config import ROOT

_MODEL_CACHE: dict = {}

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")


class LocalWhisper:
    def __init__(self, model: str = "small", device: str = "auto", compute_type: str = "auto",
                 language: str | None = "zh", download_root: str = "", beam_size: int = 5):
        self._model_name = model
        self._device = device
        self._compute_type = compute_type
        self._language = language
        self._download_root = download_root or str(ROOT / ".cache" / "hf")
        self._beam_size = max(1, int(beam_size or 1))
        self._model = None

    def _ensure(self):
        if self._model is not None:
            return self._model
        from faster_whisper import WhisperModel

        Path(self._download_root).mkdir(parents=True, exist_ok=True)
        key = (self._model_name, self._device, self._compute_type, self._download_root)
        model = _MODEL_CACHE.get(key)
        if model is None:
            try:
                model = WhisperModel(self._model_name, device=self._device,
                                     compute_type=self._compute_type,
                                     download_root=self._download_root)
            except Exception:  # noqa: BLE001
                model = WhisperModel(self._model_name, device="cpu", compute_type="int8",
                                     download_root=self._download_root)
            _MODEL_CACHE[key] = model
        self._model = model
        return model

    def transcribe(self, audio_path: str) -> str:
        model = self._ensure()
        segments, _info = model.transcribe(
            audio_path, language=self._language, beam_size=self._beam_size,
            vad_filter=True, condition_on_previous_text=False,
            no_speech_threshold=0.6, log_prob_threshold=-1.0,
        )
        return "".join(seg.text for seg in segments).strip()
