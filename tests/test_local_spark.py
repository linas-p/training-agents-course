"""GB10 memory sizing. These tests do not need a GPU: they force the Spark path with an env var."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import local_spark


@pytest.fixture(autouse=True)
def spark_env(monkeypatch):
    monkeypatch.setenv("TRAINING_AGENTS_UNIFIED_MEMORY", "0")
    monkeypatch.delenv("SPARK_VLLM_GPU_MEMORY_UTILIZATION", raising=False)
    monkeypatch.delenv("SPARK_VLLM_EXTRA_ARGS", raising=False)
    monkeypatch.delenv("SPARK_VLLM_ATTENTION_BACKEND", raising=False)
    monkeypatch.setattr(local_spark, "cuda_free_gb", lambda: None)


def test_discrete_gpu_is_unchanged(monkeypatch):
    monkeypatch.setattr(local_spark, "meminfo_gb", lambda: (121.0, 100.0))
    assert local_spark.colocate_utilization(0.25) == 0.25
    assert local_spark.serve_args("Qwen/Qwen3-1.7B", max_model_len_set=False) == []


def test_colocate_keeps_the_a100_budget(monkeypatch):
    monkeypatch.setenv("TRAINING_AGENTS_UNIFIED_MEMORY", "1")
    monkeypatch.setattr(local_spark, "meminfo_gb", lambda: (121.7, 100.0))
    frac = local_spark.colocate_utilization(0.25)
    # 0.25 of an 80 GiB card is 20 GiB, which is 20/121.7 of the unified pool.
    assert frac == pytest.approx(20 / 121.7, abs=0.001)


def test_serve_caps_small_and_large_models(monkeypatch):
    monkeypatch.setenv("TRAINING_AGENTS_UNIFIED_MEMORY", "1")
    monkeypatch.setattr(local_spark, "meminfo_gb", lambda: (121.7, 100.0))
    small = local_spark.serve_args("Qwen/Qwen3-1.7B", max_model_len_set=False)
    large = local_spark.serve_args("Qwen/Qwen3-32B", max_model_len_set=False)
    assert small[small.index("--gpu-memory-utilization") + 1] == "0.35"
    assert "--max-model-len" in small and small[small.index("--max-model-len") + 1] == "8192"
    assert small[small.index("--attention-backend") + 1] == "TRITON_ATTN"
    assert large[large.index("--gpu-memory-utilization") + 1] == "0.62"
    assert large[large.index("--max-model-len") + 1] == "16384"
    assert large[large.index("--attention-backend") + 1] == "TRITON_ATTN"
    packed = local_spark.serve_args(
        "Qwen/Qwen3-32B", max_model_len_set=False, quantized_4bit=True
    )
    assert packed[packed.index("--gpu-memory-utilization") + 1] == "0.35"
    assert packed[packed.index("--max-model-len") + 1] == "8192"
    assert packed[packed.index("--linear-backend") + 1] == "b12x"
    assert "--linear-backend" not in large


def test_serve_respects_an_explicit_context_length(monkeypatch):
    monkeypatch.setenv("TRAINING_AGENTS_UNIFIED_MEMORY", "1")
    monkeypatch.setattr(local_spark, "meminfo_gb", lambda: (121.7, 100.0))
    args = local_spark.serve_args("Qwen/Qwen3-1.7B", max_model_len_set=True)
    assert "--max-model-len" not in args


def test_cuda_free_shrinks_the_pool(monkeypatch):
    monkeypatch.setenv("TRAINING_AGENTS_UNIFIED_MEMORY", "1")
    monkeypatch.setattr(local_spark, "meminfo_gb", lambda: (121.7, 100.0))
    monkeypatch.setattr(local_spark, "cuda_free_gb", lambda: 40.0)
    args = local_spark.serve_args("Qwen/Qwen3-32B", max_model_len_set=True)
    # 40 GiB free, minus a 6 GiB margin, over 121.7 GiB.
    assert args[args.index("--gpu-memory-utilization") + 1] == "0.28"


def test_forced_utilization_and_extra_args(monkeypatch):
    monkeypatch.setenv("TRAINING_AGENTS_UNIFIED_MEMORY", "1")
    monkeypatch.setenv("SPARK_VLLM_GPU_MEMORY_UTILIZATION", "0.22")
    monkeypatch.setenv("SPARK_VLLM_EXTRA_ARGS", "--enforce-eager")
    monkeypatch.setattr(local_spark, "meminfo_gb", lambda: (121.7, 100.0))
    args = local_spark.serve_args("Qwen/Qwen3-8B", max_model_len_set=True)
    assert args[args.index("--gpu-memory-utilization") + 1] == "0.22"
    assert args[args.index("--attention-backend") + 1] == "TRITON_ATTN"
    assert args[-1] == "--enforce-eager"
    assert local_spark.colocate_utilization(0.25) == pytest.approx(0.22)


def test_attention_backend_can_be_left_to_vllm(monkeypatch):
    monkeypatch.setenv("TRAINING_AGENTS_UNIFIED_MEMORY", "1")
    monkeypatch.setenv("SPARK_VLLM_ATTENTION_BACKEND", "auto")
    monkeypatch.setattr(local_spark, "meminfo_gb", lambda: (121.7, 100.0))
    args = local_spark.serve_args("Qwen/Qwen3-1.7B", max_model_len_set=True)
    assert "--attention-backend" not in args
    assert local_spark.attention_backend() is None


def test_colocated_llm_gets_the_spark_backend(monkeypatch):
    import enum
    import types

    monkeypatch.setenv("TRAINING_AGENTS_UNIFIED_MEMORY", "1")

    class AttentionBackendEnum(enum.Enum):
        TRITON_ATTN = "triton"
        FLASHINFER = "flashinfer"

    seen = {}

    class LLM:
        def __init__(self, model, **kwargs):
            seen["model"] = model
            seen["kwargs"] = kwargs

    vllm = types.ModuleType("vllm")
    vllm.LLM = LLM
    registry = types.ModuleType("vllm.v1.attention.backends.registry")
    registry.AttentionBackendEnum = AttentionBackendEnum
    for name in ("vllm.v1", "vllm.v1.attention", "vllm.v1.attention.backends"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, "vllm", vllm)
    monkeypatch.setitem(sys.modules, "vllm.v1.attention.backends.registry", registry)

    local_spark.install_vllm_spark_defaults()
    vllm.LLM("Qwen/Qwen3-1.7B", gpu_memory_utilization=0.2)
    assert seen["kwargs"]["attention_backend"] is AttentionBackendEnum.TRITON_ATTN

    vllm.LLM("Qwen/Qwen3-1.7B", attention_backend="FLASHINFER")
    assert seen["kwargs"]["attention_backend"] == "FLASHINFER"

    local_spark.install_vllm_spark_defaults()
    vllm.LLM("Qwen/Qwen3-1.7B")
    assert seen["kwargs"]["attention_backend"] is AttentionBackendEnum.TRITON_ATTN
