"""CIM 总控入口：``python voice/control.py``。

用法：
    python voice/control.py                     # 打开可视化总控（默认 configs/voice.yaml）
    python voice/control.py --config configs/voice.yaml
    python voice/control.py --check             # 预检环境/模型/端口后退出
    python voice/control.py --headless          # 无 GUI 纯命令行问答

若当前解释器不是共享 venv（缺 PyQt5 / torch，总控会打不开），自动改用 venv python 重新启动。
"""
import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

ROOT = Path(__file__).resolve().parent.parent          # CIM
WORKSPACE = ROOT.parent                                # 工作区 = 仓库根的上一级

#: 共享 venv 解释器（PyQt5 / torch 都装在这里）
VENV_PY = str(WORKSPACE / ".venv" / "Scripts" / "python.exe")


def _set_env() -> None:
    """缓存一律落在仓库 .cache/ 下（先设好再导入重依赖，避免污染用户目录）。"""
    os.environ.setdefault("HF_HOME", str(ROOT / ".cache" / "hf"))
    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    os.environ.setdefault("TORCH_HOME", str(ROOT / ".cache" / "torch"))


def _run_in_venv() -> int | None:
    """非 venv 解释器时用 venv python 重新启动；返回其退出码（已在 venv 内则返回 None）。"""
    if os.environ.get("CIM_VENV") == "1" or not os.path.isfile(VENV_PY):
        return None
    if os.path.normcase(os.path.realpath(sys.executable)) == os.path.normcase(os.path.realpath(VENV_PY)):
        return None
    import subprocess

    env = dict(os.environ, CIM_VENV="1")
    return subprocess.run([VENV_PY, os.path.abspath(__file__), *sys.argv[1:]], env=env).returncode


def _banner(cfg, cfg_path: str) -> None:
    print("=" * 64)
    print(" CIM 总控  ·  心智核心(CIM) + 语音壳")
    print("=" * 64)
    print(f"  配置        : {cfg_path}")
    print(f"  CIM         : embed={cfg.cim.embed} device={cfg.cim.device} "
          f"policy={cfg.cim.policy} alpha={cfg.cim.pred_err_gain} "
          f"scope={cfg.cim.online_scope} mode={cfg.cim.output_mode}")
    print(f"  本地 Qwen   : {cfg.llm.base_url} model={cfg.llm.model} "
          f"n_gpu_layers={cfg.llm.n_gpu_layers}")
    print(f"  语音        : {'开' if cfg.voice.enable else '关'}   "
          f"耳朵={'开' if cfg.ears.enable else '关'}   "
          f"摄像头={'开' if cfg.camera.enable else '关'}   "
          f"RVC={'开' if cfg.rvc.enable else '关'}")
    print(f"  工具        : {'开' if cfg.tools.enable else '关'}"
          f"{'（干跑）' if cfg.tools.dry_run else ''}   "
          f"搜索后端={cfg.tools.web.search_backend}")
    print("=" * 64)


def _check(cfg) -> int:
    """预检：环境 / 依赖 / 模型 / 端口。返回 0 表示无致命问题。"""
    from voice.core.llm import DEFAULT_MODEL, LLMClient

    ok = True
    print("[check] python :", sys.executable)
    try:
        import torch

        print("[check] torch  :", torch.__version__, "cuda:", torch.cuda.is_available())
    except Exception as e:  # noqa: BLE001
        ok = False
        print("[check] torch  : 缺失 ->", e)
    try:
        import PyQt5  # noqa: F401

        print("[check] PyQt5  : ok")
    except Exception as e:  # noqa: BLE001
        ok = False
        print("[check] PyQt5  : 缺失 ->", e)
    print("[check] Qwen模型:", DEFAULT_MODEL, "存在" if DEFAULT_MODEL.exists() else "缺失")
    ok = ok and DEFAULT_MODEL.exists()
    try:
        from voice.mind.embedder import TextEmbedder

        e = TextEmbedder(mode=cfg.cim.embed)
        v = e.encode("环境自检")
        print(f"[check] {cfg.cim.embed:4s}编码: dim={v.shape[0]} ok")
    except Exception as e:  # noqa: BLE001
        ok = False
        print("[check] 文本编码: 失败 ->", e)
    print("[check] LLM连通 :", LLMClient(cfg.llm).status_text())
    print("[check] 结果    :", "OK" if ok else "有缺失（见上）")
    return 0 if ok else 1


def _headless(cfg) -> int:
    """无 GUI 命令行问答（Ctrl+C 退出）。"""
    from voice.app.loop import VoiceEngine

    engine = VoiceEngine(cfg, on_event=lambda k, m: print(f"[{k}] {m}"))
    engine.start()
    try:
        while True:
            line = input("> ").strip()
            if not line:
                continue
            engine.respond(line, source="text")
    except (KeyboardInterrupt, EOFError):
        pass
    finally:
        engine.stop()
    return 0


def main() -> int:
    _set_env()
    code = _run_in_venv()
    if code is not None:
        return code

    ap = argparse.ArgumentParser(add_help=True)
    ap.add_argument("--config", default=str(ROOT / "configs" / "voice.yaml"))
    ap.add_argument("--check", action="store_true", help="预检环境/模型/端口后退出")
    ap.add_argument("--headless", action="store_true", help="无 GUI 命令行问答")
    args = ap.parse_args()

    from voice.config import load_config

    cfg = load_config(args.config)
    _banner(cfg, args.config)

    if args.check:
        return _check(cfg)
    if args.headless:
        return _headless(cfg)

    from voice.app.gui import main as gui_main

    return gui_main(args.config)


if __name__ == "__main__":
    raise SystemExit(main())
