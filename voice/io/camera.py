"""摄像头：抓帧 -> CIM 的 ``vision`` 模态（可选，需 ``opencv-python``）。

延迟导入 cv2；未安装或打不开摄像头时给出清晰错误，不影响其它功能。
"""
from __future__ import annotations

import threading
import time
from typing import Callable


def available() -> bool:
    import importlib.util

    return importlib.util.find_spec("cv2") is not None


class CameraSource:
    """后台线程按 fps 抓帧，回调原始 BGR 帧（H×W×3）。"""

    def __init__(self, device: int = 0, fps: float = 5.0):
        self.device = int(device)
        self.fps = float(fps)
        self._cap = None
        self._stop = threading.Event()
        self._stop.set()
        self._thread: threading.Thread | None = None
        self.status = "未启动"

    @property
    def running(self) -> bool:
        return not self._stop.is_set()

    def start(self, on_frame: Callable[[object], None]) -> None:
        if not self._stop.is_set():
            return
        import cv2  # 延迟导入（可选依赖）

        self._cap = cv2.VideoCapture(self.device)
        if not self._cap.isOpened():
            raise RuntimeError(f"无法打开摄像头 device={self.device}")
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, args=(on_frame,),
                                        daemon=True, name="Camera")
        self._thread.start()
        self.status = "采集中"

    def _loop(self, on_frame) -> None:
        interval = 1.0 / max(1e-3, self.fps)
        while not self._stop.is_set():
            t0 = time.time()
            ok, frame = self._cap.read()
            if ok:
                try:
                    on_frame(frame)
                except Exception:
                    pass
            dt = time.time() - t0
            if dt < interval:
                time.sleep(interval - dt)

    def stop(self) -> None:
        if self._stop.is_set():
            return
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        if self._cap is not None:
            try:
                self._cap.release()
            except Exception:
                pass
            self._cap = None
        self.status = "已停止"
