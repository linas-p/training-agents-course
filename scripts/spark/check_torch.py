# /// script
# requires-python = ">=3.12"
# dependencies = ["torch==2.15.0", "numpy"]
# ///

"""Confirm the PyTorch pin from scripts/unit2/train_sft.py can run a bf16 matmul on this GPU."""

import torch

def main() -> None:
    print(f"torch {torch.__version__}")
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is not available to PyTorch")
    name = torch.cuda.get_device_name(0)
    cap = torch.cuda.get_device_capability(0)
    free_b, total_b = torch.cuda.mem_get_info()
    print(f"device {name} compute {cap[0]}.{cap[1]}")
    print(f"CUDA memory {free_b / 1024**3:.1f} GiB free / {total_b / 1024**3:.1f} GiB total")
    left = torch.randn(1024, 1024, device="cuda", dtype=torch.bfloat16)
    right = torch.randn(1024, 1024, device="cuda", dtype=torch.bfloat16)
    out = left @ right
    torch.cuda.synchronize()
    print(f"bf16 matmul ok ({float(out[0, 0]):.3f})")
    if "GB10" in name:
        print("GB10 detected. scripts/local_spark.py will size vLLM for unified memory.")


if __name__ == "__main__":
    main()
