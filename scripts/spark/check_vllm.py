# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "vllm==0.35.0",
#     "transformers==5.25.1",
# ]
# ///

"""Confirm the vLLM pin used by the eval and training scripts imports and sees the GPU.

This does not load a model. The Unit 1 smoke target does that.
"""

import torch
import vllm


def main() -> None:
    print(f"vllm {vllm.__version__}")
    print(f"torch {torch.__version__}")
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is not available to the vLLM environment")
    free_b, total_b = torch.cuda.mem_get_info()
    print(f"device {torch.cuda.get_device_name(0)}")
    print(f"CUDA memory {free_b / 1024**3:.1f} GiB free / {total_b / 1024**3:.1f} GiB total")
    print("vLLM import ok")


if __name__ == "__main__":
    main()
