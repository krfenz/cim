"""RVC 单次转换脚本（必须用 RVC 自带的 runtime python 运行）。

移植自 bink/rvc_convert.py。
    <RVC>/runtime/python.exe rvc_convert.py in.mp3 out.wav --model deng.pth
"""
import argparse
import os
import sys

RVC_ROOT = os.environ.get("RVC_ROOT", "").strip()


def main():
    if not RVC_ROOT:
        print("未设置 RVC_ROOT：请指向 RVC 安装目录（内含 runtime/python.exe）", file=sys.stderr)
        return 2
    parser = argparse.ArgumentParser()
    parser.add_argument("input")
    parser.add_argument("output")
    parser.add_argument("--model", default="deng.pth")
    parser.add_argument("--index", default="")
    parser.add_argument("--f0-up", type=int, default=0)
    parser.add_argument("--f0-method", default="rmvpe")
    parser.add_argument("--index-rate", type=float, default=0.75)
    parser.add_argument("--resample-sr", type=int, default=0)
    parser.add_argument("--rms-mix-rate", type=float, default=0.25)
    parser.add_argument("--protect", type=float, default=0.33)
    args = parser.parse_args()

    os.chdir(RVC_ROOT)
    sys.path.insert(0, RVC_ROOT)
    os.environ["PATH"] = RVC_ROOT + os.pathsep + os.environ.get("PATH", "")
    os.environ.setdefault("weight_root", "assets/weights")
    os.environ.setdefault("index_root", "logs")
    os.environ.setdefault("outside_index_root", "assets/indices")
    os.environ.setdefault("rmvpe_root", "assets/rmvpe")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    sys.argv = [sys.argv[0]]

    import soundfile as sf

    from configs.config import Config
    from infer.vc.modules import VC
    from infer.vc.utils import get_index_path_from_model

    config = Config()
    vc = VC(config)
    vc.get_vc(args.model)

    index_path = args.index or get_index_path_from_model(args.model)
    info, result = vc.vc_single(
        0, args.input, args.f0_up, args.f0_method, index_path, args.index_rate,
        args.resample_sr, args.rms_mix_rate, args.protect,
    )
    print(info)
    if result is None or result[1] is None:
        print("转换失败")
        sys.exit(1)
    tgt_sr, audio = result
    sf.write(args.output, audio, tgt_sr)
    print("saved:", args.output)


if __name__ == "__main__":
    main()
