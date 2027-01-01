"""DGX Spark / NVIDIA GB10 adjustments for the course scripts.

HF Jobs runs each script as a single uploaded file on a discrete GPU, so the scripts
keep that path. When you run them from this checkout on a GB10, they load this module
and size vLLM for unified memory. On any other machine the helpers leave the course
defaults alone.

GB10 shares one memory pool between the CPU and the GPU. nvidia-smi does not report a
separate framebuffer (the memory column is "Not Supported"). vLLM's default
``--gpu-memory-utilization 0.9`` is a fraction of that whole pool, so the reservation
that is safe on an L4 or an A100 can fill the machine the OS is running on. The
fractions below keep the same absolute vLLM budget the course uses on an 80 GB GPU.

vLLM 0.35's default attention backend on this GPU is a FlashAttention build whose
PTX the GB10 driver rejects (``cudaErrorUnsupportedPtxVersion``). ``--enforce-eager``
does not change that kernel. On a Spark, serve and colocated ``vLLM.LLM`` use
``TRITON_ATTN``, which Triton compiles with the local CUDA toolchain. Set
``SPARK_VLLM_ATTENTION_BACKEND=auto`` to leave the choice to vLLM, or to another
backend name such as ``FLASHINFER``.
"""

from __future__ import annotations

import os
import shlex
import subprocess
import sys

# Course training jobs use an 80 GB A100. Colocated vLLM is given a fraction of that card.
_A100_GIB = 80.0


def unified_memory_gpu() -> bool:
    """True on NVIDIA GB10 (DGX Spark), where CPU and GPU share one memory pool.

    ``TRAINING_AGENTS_UNIFIED_MEMORY=1`` forces the Spark path (tests, or a machine
    whose GPU name is not visible). ``=0`` forces the discrete-GPU path.
    """
    override = os.environ.get("TRAINING_AGENTS_UNIFIED_MEMORY")
    if override == "1":
        return True
    if override == "0":
        return False
    try:
        name = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=15,
        )
    except (OSError, subprocess.SubprocessError):
        return False
    return any(token in name for token in ("GB10", "GB200"))


def meminfo_gb() -> tuple[float, float]:
    """``(MemTotal, MemAvailable)`` in GiB from ``/proc/meminfo``."""
    total = avail = 0.0
    with open("/proc/meminfo") as handle:
        for line in handle:
            if line.startswith("MemTotal:"):
                total = int(line.split()[1]) / 1024**2
            elif line.startswith("MemAvailable:"):
                avail = int(line.split()[1]) / 1024**2
    return total, avail


def cuda_free_gb() -> float | None:
    """GiB ``torch.cuda.mem_get_info`` reports as free, or None if CUDA cannot answer.

    Queried in a child process so this process does not keep a CUDA context before
    vLLM starts. On GB10 that number can be lower than ``MemAvailable`` while the
    page cache still looks free to ``free -h``. vLLM refuses a pool larger than it.
    """
    code = (
        "import torch\n"
        "free = torch.cuda.mem_get_info()[0] if torch.cuda.is_available() else -1\n"
        "print(free)\n"
    )
    try:
        out = subprocess.check_output(
            [sys.executable, "-c", code],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=120,
        )
        free = int(out.strip().splitlines()[-1])
    except (OSError, subprocess.SubprocessError, ValueError):
        return None
    if free < 0:
        return None
    return free / 1024**3


def prepare_process() -> None:
    """Process-wide settings that are safe on GB10 and unused on a discrete GPU.

    Call this before starting vLLM. A child process inherits the variables.
    """
    if not unified_memory_gpu():
        return
    # The fork start method plus CUDA on aarch64 often fails the vLLM worker.
    os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    # cudaMalloc on GB10 succeeds until Linux is already out of memory. A per-process
    # fraction is what makes the caching allocator actually give memory back.
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
    # FlashInfer and the GB10 NVFP4 kernel look for the local toolkit. The
    # desktop PATH often has neither nvcc nor ninja.
    cuda_home = "/usr/local/cuda"
    if os.path.isdir(cuda_home):
        os.environ.setdefault("CUDA_HOME", cuda_home)
        cuda_bin = os.path.join(cuda_home, "bin")
        path = os.environ.get("PATH", "")
        if cuda_bin not in path.split(":"):
            os.environ["PATH"] = cuda_bin + (":" + path if path else "")


def cap_cuda_cache() -> None:
    """Stop a training process from pinning the whole unified pool.

    No-op when this is not a GB10. Call it before the trainer allocates.
    """
    prepare_process()
    if not unified_memory_gpu():
        return
    fraction = float(os.environ.get("SPARK_PYTORCH_MEMORY_FRACTION", "0.80"))
    import torch

    if not torch.cuda.is_available():
        print("[spark] CUDA is not available to PyTorch. The GB10 is not usable for these runs.", flush=True)
        return
    torch.cuda.set_per_process_memory_fraction(fraction)
    install_vllm_spark_defaults()
    free_b, total_b = torch.cuda.mem_get_info()
    print(
        f"[spark] GB10 {torch.cuda.get_device_name(0)}: this process may use {fraction:.0%} of unified memory "
        f"(CUDA reports {free_b / 1024**3:.0f} GiB free of {total_b / 1024**3:.0f} GiB)",
        flush=True,
    )


def colocate_utilization(requested: float, assumed_total_gib: float = _A100_GIB) -> float:
    """Turn an A100 memory fraction into the same number of GiB on a GB10.

    ``0.25`` on an 80 GB card is 20 GiB. On a Spark that is about ``0.16`` of the
    unified pool, which leaves the rest for the student, the teacher and the OS.
    Pass the fraction you would have used on the A100, not a fraction that was
    already scaled for the Spark.
    """
    if not unified_memory_gpu():
        return requested
    total, avail = meminfo_gb()
    forced = os.environ.get("SPARK_VLLM_GPU_MEMORY_UTILIZATION")
    if forced:
        frac = float(forced)
    elif total <= 0:
        frac = requested
    else:
        target = requested * assumed_total_gib
        room = max(8.0, avail - 28.0)
        cuda_free = cuda_free_gb()
        if cuda_free:
            room = min(room, max(4.0, cuda_free - 8.0))
        target = min(target, room)
        frac = min(0.40, max(0.08, target / total))
    print(
        f"[spark] colocated vLLM memory fraction {requested:.2f} (sized for an {_A100_GIB:.0f} GiB GPU) "
        f"-> {frac:.2f} of unified memory ({avail:.0f} GiB available of {total:.0f} GiB)",
        flush=True,
    )
    return frac


def _large_model(model: str) -> bool:
    return any(tag in model for tag in ("32B", "30B", "27B", "70B", "72B", "65B"))


def attention_backend() -> str | None:
    """vLLM attention backend for a Spark, or None to leave vLLM's default.

    ``SPARK_VLLM_ATTENTION_BACKEND=auto`` (or an empty value) opts out.
    """
    if not unified_memory_gpu():
        return None
    name = os.environ.get("SPARK_VLLM_ATTENTION_BACKEND", "TRITON_ATTN").strip()
    if not name or name.lower() == "auto":
        return None
    return name


def install_vllm_spark_defaults() -> None:
    """Make colocated ``vllm.LLM`` use the Spark attention backend.

    TRL 1.20 builds the engine inside the trainer and does not forward an
    attention backend. Patching ``LLM.__init__`` is the hook that still applies.
    No-op when vLLM is not installed (Unit 2 SFT) or this is not a Spark.
    A ``vllm serve`` subprocess does not see this patch; ``serve_args`` passes
    the same choice on the command line.
    """
    backend = attention_backend()
    if backend is None:
        return
    try:
        import vllm
        from vllm.v1.attention.backends.registry import AttentionBackendEnum
    except ImportError:
        return
    if getattr(vllm.LLM.__init__, "_spark_wrapped", False):
        return
    original = vllm.LLM.__init__

    def wrapped(self, *args, **kwargs):
        chosen = attention_backend()
        if chosen and kwargs.get("attention_backend") is None:
            try:
                kwargs["attention_backend"] = AttentionBackendEnum[chosen.upper()]
            except KeyError as exc:
                raise RuntimeError(
                    f"SPARK_VLLM_ATTENTION_BACKEND={chosen!r} is not a vLLM attention backend"
                ) from exc
        return original(self, *args, **kwargs)

    wrapped._spark_wrapped = True
    vllm.LLM.__init__ = wrapped


def serve_args(model: str, *, max_model_len_set: bool, quantized_4bit: bool = False) -> list[str]:
    """Extra ``vllm serve`` arguments. Empty on a discrete GPU, so HF Jobs is unchanged.

    ``quantized_4bit`` is a 32B-class teacher served as NVFP4 weights. Those
    weights are about a quarter of the bf16 checkpoint, so the serve uses the
    smaller memory budget instead of the bf16 32B one.
    """
    if not unified_memory_gpu():
        return []
    total, avail = meminfo_gb()
    large = _large_model(model) and not quantized_4bit
    forced = os.environ.get("SPARK_VLLM_GPU_MEMORY_UTILIZATION")
    if forced:
        frac = float(forced)
    elif total <= 0:
        frac = 0.55 if large else 0.30
    else:
        # Small course models (1.7B, 8B) do not need a big KV cache. A 32B teacher in
        # bf16 is about 64 GiB of weights, so it needs most of a free Spark.
        reserve = 18.0 if large else 32.0
        cap = 0.62 if large else 0.35
        frac = min(cap, max(0.0, avail - reserve) / total)
        cuda_free = cuda_free_gb()
        if cuda_free and total:
            # Stay under the memory CUDA will actually hand out, with a small margin.
            frac = min(frac, max(0.0, cuda_free - 6.0) / total)
    extra = ["--gpu-memory-utilization", f"{frac:.2f}"]
    if not max_model_len_set:
        # The agent loop stays under this. The model's full context would spend the
        # unified pool on KV cache these exercises never read.
        extra += ["--max-model-len", "16384" if large else "8192"]
    pool = frac * total if total else 0.0
    print(
        f"[spark] vLLM serve {model}{' 4-bit' if quantized_4bit else ''}: --gpu-memory-utilization {frac:.2f} "
        f"(about {pool:.0f} GiB; {avail:.0f} GiB available of {total:.0f} GiB)",
        flush=True,
    )
    need = 70.0 if large else 8.0
    if pool and pool < need:
        print(
            f"[spark] WARNING: that pool is under {need:.0f} GiB. Close other programs and retry, "
            "or set SPARK_VLLM_GPU_MEMORY_UTILIZATION. A 32B bf16 teacher needs a mostly idle Spark.",
            flush=True,
        )
    backend = attention_backend()
    if backend:
        # Before SPARK_VLLM_EXTRA_ARGS, so an explicit extra --attention-backend wins.
        extra += ["--attention-backend", backend]
        print(f"[spark] vLLM attention backend: {backend}", flush=True)
    if quantized_4bit:
        # vLLM's auto choice on SM 12.1 is Marlin, and that build's PTX is
        # rejected by driver 580. b12x is the NVFP4 kernel this GB10 can run.
        extra += ["--linear-backend", "b12x"]
        print("[spark] vLLM linear backend: b12x", flush=True)
    extra_args = os.environ.get("SPARK_VLLM_EXTRA_ARGS", "").strip()
    if extra_args:
        extra += shlex.split(extra_args)
    return extra
