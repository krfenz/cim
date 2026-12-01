"""本地 Qwen 服务入口：用 llama.cpp 起 OpenAI 兼容服务（离线语言基座）。

用法（在 CIM 根目录）：
    python voice/llm_server.py                       # 默认 models/ 下的 Qwen2.5-3B，127.0.0.1:8000
    python voice/llm_server.py --port 8001 --n-gpu-layers -1

服务暴露 /v1/chat/completions（OpenAI 兼容），供 ``voice/core/llm.py`` 调用。
默认纯 CPU（``--n-gpu-layers 0``）；显存够时用 ``-1`` 全放 GPU。按 Ctrl+C 停止。
"""
import argparse
import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL = str(ROOT / "models" / "qwen2.5-3b-instruct-q4_k_m.gguf")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL, help="GGUF 模型路径")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--n-ctx", type=int, default=2048)
    ap.add_argument("--n-gpu-layers", type=int, default=0,
                    help="0=纯 CPU；-1=全部放 GPU（需 CUDA 版 llama-cpp-python）")
    ap.add_argument("--chat-format", default="chatml", help="Qwen2.5 用 chatml")
    args = ap.parse_args()

    if not os.path.isfile(args.model):
        print(f"模型文件不存在：{args.model}")
        return 1

    cmd = [sys.executable, "-m", "llama_cpp.server",
           "--model", args.model, "--host", args.host, "--port", str(args.port),
           "--n_ctx", str(args.n_ctx), "--n_gpu_layers", str(args.n_gpu_layers),
           "--chat_format", args.chat_format]
    print(f"本地 Qwen 服务：{Path(args.model).name} @ http://{args.host}:{args.port}/v1 "
          f"(n_ctx={args.n_ctx}, n_gpu_layers={args.n_gpu_layers})")
    print("（按 Ctrl+C 停止）")
    try:
        subprocess.run(cmd, check=True)
    except KeyboardInterrupt:
        print("\n已停止。")
    except FileNotFoundError:
        print("未安装 llama-cpp-python，请先安装（见 requirements.txt）。")
        return 1
    except subprocess.CalledProcessError as e:
        print(f"启动失败（exit {e.returncode}）。")
        return e.returncode
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
