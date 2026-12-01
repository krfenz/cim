"""环境自检：torch / CUDA / 显存 / bf16 / 一次前向。"""
import torch


def main():
    print("torch:", torch.__version__)
    print("cuda available:", torch.cuda.is_available())
    if torch.cuda.is_available():
        print("device:", torch.cuda.get_device_name(0))
        print("capability:", torch.cuda.get_device_capability(0))
        print("total mem GB:", round(torch.cuda.get_device_properties(0).total_memory / 1e9, 2))
        print("bf16 supported:", torch.cuda.is_bf16_supported())
        x = torch.randn(1024, 1024, device="cuda")
        y = x @ x
        torch.cuda.synchronize()
        print("matmul ok:", tuple(y.shape), y.dtype)
        torch.cuda.empty_cache()
    else:
        print("WARNING: CUDA 不可用，训练会退回 CPU")


if __name__ == "__main__":
    main()
