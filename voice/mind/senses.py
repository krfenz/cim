"""感官前端：把原始音频 / 摄像头帧变成 CIM 能吃的模态张量（零新依赖）。

- ``log_mel``   : 音频(1D float32) -> 对数梅尔谱 (n_mels, frames)，喂 ``audio`` 模态。
- ``frame_to_tensor`` : 图像(H×W×3) -> (1,3,size,size) float，喂 ``vision`` 模态。

只用 numpy 实现（不引 librosa / torchaudio / opencv），符合“依赖全部在工作区”的约束。
"""
from __future__ import annotations

import numpy as np


def _hz_to_mel(f):
    return 2595.0 * np.log10(1.0 + np.asarray(f, dtype=np.float64) / 700.0)


def _mel_to_hz(m):
    return 700.0 * (10.0 ** (np.asarray(m, dtype=np.float64) / 2595.0) - 1.0)


def mel_filterbank(sr: int, n_fft: int, n_mels: int, fmin: float = 0.0, fmax: float | None = None):
    """三角梅尔滤波器组，形状 (n_mels, n_fft//2+1)。"""
    fmax = fmax if fmax is not None else sr / 2.0
    n_freq = n_fft // 2 + 1
    freqs = np.linspace(0.0, sr / 2.0, n_freq)
    mel_pts = np.linspace(_hz_to_mel(fmin), _hz_to_mel(fmax), n_mels + 2)
    hz_pts = _mel_to_hz(mel_pts)
    fb = np.zeros((n_mels, n_freq), dtype=np.float32)
    for i in range(n_mels):
        lo, mid, hi = hz_pts[i], hz_pts[i + 1], hz_pts[i + 2]
        left = (freqs - lo) / max(1e-6, mid - lo)
        right = (hi - freqs) / max(1e-6, hi - mid)
        fb[i] = np.clip(np.minimum(left, right), 0.0, None)
    return fb


def log_mel(audio, sr: int = 16000, n_mels: int = 64, frames: int = 16,
            n_fft: int = 512, hop: int | None = None, fmin: float = 0.0,
            fmax: float | None = None) -> np.ndarray:
    """1D 音频 -> (n_mels, frames) 对数梅尔谱。

    不足一帧则补零；帧数多于 ``frames`` 取最后 ``frames`` 帧。
    """
    x = np.asarray(audio, dtype=np.float32).reshape(-1)
    if x.size == 0:
        return np.zeros((n_mels, frames), dtype=np.float32)
    hop = int(hop or max(1, n_fft // 4))
    if x.size < n_fft:
        x = np.pad(x, (n_fft - x.size, 0))
    n_frames = 1 + (x.size - n_fft) // hop
    win = np.hanning(n_fft).astype(np.float32)
    spec = np.empty((n_frames, n_fft // 2 + 1), dtype=np.float32)
    for i in range(n_frames):
        seg = x[i * hop:i * hop + n_fft] * win
        spec[i] = np.abs(np.fft.rfft(seg)).astype(np.float32)
    fb = mel_filterbank(sr, n_fft, n_mels, fmin, fmax)
    mel = spec @ fb.T                                   # (n_frames, n_mels)
    if mel.shape[0] >= frames:
        mel = mel[-frames:]
    else:
        mel = np.pad(mel, ((frames - mel.shape[0], 0), (0, 0)))
    logm = np.log(mel + 1e-6)
    return logm.T.astype(np.float32)                    # (n_mels, frames)


def frame_to_tensor(frame, size: int = 64) -> np.ndarray:
    """图像(H×W×3 或 H×W) -> (1,3,size,size) float32（最近邻缩放，免 opencv）。"""
    img = np.asarray(frame)
    if img.ndim == 2:
        img = np.stack([img] * 3, axis=-1)
    if img.dtype != np.float32:
        img = img.astype(np.float32)
        if img.max() > 1.5:
            img = img / 255.0
    h, w = img.shape[:2]
    ys = (np.arange(size) * h / size).astype(np.int64).clip(0, h - 1)
    xs = (np.arange(size) * w / size).astype(np.int64).clip(0, w - 1)
    small = img[ys][:, xs]                              # (size, size, 3)
    return np.transpose(small, (2, 0, 1))[None].astype(np.float32)   # (1,3,size,size)
