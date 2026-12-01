"""RVC 变声：edge-tts 生成的基础语音 -> 目标音色。

移植自 bink/rvc.py。RVC 使用自带 runtime python，通过常驻子进程调用，模型只加载一次。
RVC 安装目录是**外部依赖**（不随仓库分发）：用环境变量 ``RVC_ROOT`` 或配置 ``rvc.root`` 指向它。
"""
from __future__ import annotations

import json
import os
import queue
import subprocess
import threading
import time
from pathlib import Path

_HERE = Path(__file__).resolve().parent
DEFAULT_ROOT = ""


def _root(root: str | None = None) -> Path:
    return Path(root or os.environ.get("RVC_ROOT") or DEFAULT_ROOT)


class RvcWorker:
    """常驻 RVC 进程：加载一次模型，反复转换。"""

    def __init__(self, root: str | None = None):
        self.root = _root(root)
        self._proc: subprocess.Popen | None = None
        self._lock = threading.Lock()
        self._lines: "queue.Queue[str | None]" = queue.Queue()
        self._reader: threading.Thread | None = None
        self._start()

    def _read_loop(self, proc) -> None:
        try:
            if proc.stdout is not None:
                for line in iter(proc.stdout.readline, ""):
                    self._lines.put(line)
        except Exception:
            pass
        finally:
            self._lines.put(None)

    def _kill(self) -> None:
        proc, self._proc = self._proc, None
        if proc is None:
            return
        try:
            proc.terminate()
            try:
                proc.wait(timeout=3.0)
            except Exception:
                proc.kill()
                try:
                    proc.wait(timeout=2.0)
                except Exception:
                    pass
        except Exception:
            pass
        for stream in (proc.stdin, proc.stdout):
            try:
                if stream is not None:
                    stream.close()
            except Exception:
                pass

    def _wait_line(self, timeout: float) -> str | None:
        try:
            return self._lines.get(timeout=max(0.1, timeout))
        except queue.Empty:
            return None

    def _start(self):
        python = self.root / "runtime" / "python.exe"
        script = _HERE / "rvc_server.py"
        if not python.exists():
            raise FileNotFoundError(f"未找到 RVC 运行时：{python}（可用配置 rvc.root 或 RVC_ROOT 覆盖）")
        env = dict(os.environ, RVC_ROOT=str(self.root))
        self._proc = subprocess.Popen(
            [str(python), str(script)],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            text=True, encoding="utf-8", errors="ignore", bufsize=1, env=env,
        )
        self._reader = threading.Thread(target=self._read_loop, args=(self._proc,),
                                        daemon=True, name="RvcReader")
        self._reader.start()
        deadline = time.time() + 180.0
        while True:
            line = self._wait_line(deadline - time.time())
            if line is None:
                self._kill()
                raise RuntimeError("RVC 常驻进程启动超时/失败（未收到 READY）")
            if line.strip() == "READY":
                break

    def convert(self, input_path, output_path=None, model="deng.pth", f0_up=0,
                f0_method="rmvpe", index_rate=0.75, index="", resample_sr=0,
                rms_mix_rate=0.25, protect=0.33) -> Path:
        input_path = Path(input_path)
        if output_path is None:
            output_path = input_path.with_name(input_path.stem + "-rvc.wav")
        output_path = Path(output_path)
        job = json.dumps({
            "input": str(input_path), "output": str(output_path), "model": model,
            "index": index, "f0_up": f0_up, "f0_method": f0_method,
            "index_rate": index_rate, "resample_sr": resample_sr,
            "rms_mix_rate": rms_mix_rate, "protect": protect,
        }, ensure_ascii=False)
        with self._lock:
            assert self._proc is not None and self._proc.stdin and self._proc.stdout
            self._proc.stdin.write(job + "\n")
            self._proc.stdin.flush()
            deadline = time.time() + 180.0
            while True:
                line = self._wait_line(deadline - time.time())
                if line is None:
                    raise RuntimeError("RVC 转换超时")
                s = line.strip()
                if s == "OK":
                    return output_path
                if s.startswith("ERROR"):
                    raise RuntimeError(s)

    @property
    def closed(self) -> bool:
        return self._proc is None

    def close(self):
        proc, self._proc = self._proc, None
        if proc is None:
            return
        try:
            if proc.stdin:
                proc.stdin.write("QUIT\n")
                proc.stdin.flush()
        except Exception:
            pass
        self._kill()


_worker: RvcWorker | None = None
_worker_lock = threading.Lock()


def get_worker(root: str | None = None) -> RvcWorker:
    global _worker
    with _worker_lock:
        if _worker is None or _worker.closed:
            _worker = RvcWorker(root)
        return _worker


def available(root: str | None = None) -> bool:
    return (_root(root) / "runtime" / "python.exe").exists()
