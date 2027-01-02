#!/usr/bin/env bash
# Launch the course exercises on an NVIDIA DGX Spark (GB10).
# Write-up and the same commands without this wrapper: SPARK.md
#
#   ./scripts/spark/run.sh check
#   ./scripts/spark/run.sh unit1-smoke
#   ./scripts/spark/run.sh unit1
#
# Extra arguments are appended to the underlying uv command.
# HF_USER, when set, makes the full trace and training targets also push a private Hub repo.
# Extra arguments are still appended, so --push-to <you>/name overrides that.

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

export UV_PYTHON="${UV_PYTHON:-3.12}"
OUT="${OUT:-$ROOT/outputs}"
mkdir -p "$OUT"

usage() {
  cat <<EOF
Usage: ./scripts/spark/run.sh <target> [extra args passed to the script]

Targets:
  check                 PyTorch bf16 matmul, then a vLLM import
  unit1-smoke           2 MBPP problems, 1 sample, Qwen3-1.7B
  unit1                 full baseline (257 problems x 3 samples)
  unit1-thinking        baseline with thinking on, 1 sample
  unit1-retention       GSM8K retention on the base model (500 problems)
  unit2-traces-smoke    1 training problem, Qwen3-32B teacher
  unit2-traces-smoke-4bit  same smoke, 4-bit NVFP4 weights
  unit2-traces          full teacher traces, saved to outputs/mbpp-teacher-traces
  unit2-traces-4bit     full traces with 4-bit NVFP4 weights, saved to outputs/mbpp-teacher-traces-4bit
  unit2-push-traces     upload outputs/mbpp-teacher-traces to <HF_USER>/mbpp-teacher-traces
  unit2-push-traces-4bit  upload outputs/mbpp-teacher-traces-4bit to <HF_USER>/mbpp-teacher-traces-4bit
  unit2-sft-smoke       1 optimizer step on the published traces
  unit2-sft             2 epochs on the published traces
  unit2-sft-local       2 epochs on outputs/mbpp-teacher-traces
  unit2-sft-4bit        2 epochs on outputs/mbpp-teacher-traces-4bit, saved to outputs/unit2-sft-4bit
  unit2-sft-1epoch      1 epoch, separate output directory
  unit2-push-sft        upload outputs/unit2-sft to <HF_USER>/unit2-sft
  unit2-push-sft-4bit   upload outputs/unit2-sft-4bit, or outputs/unit2-sft if that is the saved run
  unit2-eval            base model vs outputs/unit2-sft
  unit3-distill-smoke   1 distillation step
  unit3-distill         150 steps, Qwen3-8B teacher, first turn
  unit3-distill-32b-4bit  150 steps, Qwen3-32B teacher in 4-bit, saved to outputs/unit3-distill-32b-4bit
  unit3-push-distill    upload outputs/unit3-distill, or outputs/unit3-distill-spark, to <HF_USER>/qwen3-1.7b-distill
  unit3-eval            base model vs outputs/unit3-distill
  unit3-distill-env     whole-episode distillation, 150 steps
  unit3-push-distill-env  upload outputs/unit3-distill-env to <HF_USER>/unit3-distill-env
  unit3-data-first      data-analysis distillation, first turn (asks for sudo)
  unit3-data-episodes   data-analysis distillation, whole episodes (asks for sudo)
  unit4-grpo-smoke      1 GRPO step
  unit4-grpo            150 GRPO steps from Qwen3-1.7B
  unit4-sft-grpo        150 GRPO steps from outputs/unit2-sft
  unit4-push-grpo       upload outputs/unit4-grpo to <HF_USER>/unit4-grpo
  unit4-push-sft-grpo   upload outputs/unit4-sft-grpo to <HF_USER>/unit4-sft-grpo
  unit4-eval            base model vs outputs/unit4-grpo
  unit4-retention       GSM8K on the base model and outputs/unit4-grpo

Environment:
  UV_PYTHON   interpreter for uv (default 3.12)
  OUT         directory for datasets and checkpoints (default ./outputs)
  HF_USER     Hub user. When set, full trace and training targets also pass --push-to
  SPARK_VLLM_GPU_MEMORY_UTILIZATION   override the Spark memory fraction
  SPARK_VLLM_ATTENTION_BACKEND       vLLM attention backend (default TRITON_ATTN; auto leaves vLLM's choice)
  SPARK_VLLM_EXTRA_ARGS               extra arguments for vllm serve, such as --enforce-eager
EOF
}

run() {
  echo "+ uv run $*"
  uv run "$@"
}

# Local targets always write the artifact. When HF_USER is set and the caller
# did not already pass --push-to, also upload that artifact as a private Hub repo.
push_if_requested() {
  local name="$1"
  shift
  local arg
  for arg in "$@"; do
    if [[ "$arg" == "--push-to" || "$arg" == --push-to=* ]]; then
      return 0
    fi
  done
  if [[ -n "${HF_USER:-}" ]]; then
    printf '%s\n' --push-to "$HF_USER/$name"
  fi
}

target="${1:-}"
if [[ -z "$target" || "$target" == "-h" || "$target" == "--help" ]]; then
  usage
  exit 0
fi
shift

case "$target" in
  check)
    run scripts/spark/check_torch.py
    run scripts/spark/check_vllm.py
    ;;
  unit1-smoke)
    run scripts/unit1/evaluate.py \
      --models Qwen/Qwen3-1.7B \
      --num-problems 2 --num-samples 1 --print-samples 1 \
      "$@"
    ;;
  unit1)
    run scripts/unit1/evaluate.py \
      --models Qwen/Qwen3-1.7B \
      --num-samples 3 \
      "$@"
    ;;
  unit1-thinking)
    run scripts/unit1/evaluate.py \
      --models Qwen/Qwen3-1.7B \
      --num-samples 1 --enable-thinking --max-tokens 8192 \
      "$@"
    ;;
  unit1-retention)
    run scripts/unit1/evaluate_retention.py \
      --models Qwen/Qwen3-1.7B \
      "$@"
    ;;
  unit2-traces-smoke)
    run scripts/unit2/generate_traces.py \
      --teacher Qwen/Qwen3-32B \
      --num-problems 1 --samples-per-problem 1 \
      --output "$OUT/mbpp-teacher-traces-smoke" \
      "$@"
    ;;
  unit2-traces)
    mapfile -t push_args < <(push_if_requested mbpp-teacher-traces "$@")
    run scripts/unit2/generate_traces.py \
      --teacher Qwen/Qwen3-32B \
      --samples-per-problem 4 \
      --output "$OUT/mbpp-teacher-traces" \
      "${push_args[@]}" \
      "$@"
    ;;
  unit2-traces-smoke-4bit)
    run scripts/unit2/generate_traces.py \
      --teacher Qwen/Qwen3-32B \
      --quantization 4bit \
      --num-problems 1 --samples-per-problem 1 \
      --output "$OUT/mbpp-teacher-traces-smoke-4bit" \
      "$@"
    ;;
  unit2-traces-4bit)
    mapfile -t push_args < <(push_if_requested mbpp-teacher-traces-4bit "$@")
    run scripts/unit2/generate_traces.py \
      --teacher Qwen/Qwen3-32B \
      --quantization 4bit \
      --samples-per-problem 4 \
      --output "$OUT/mbpp-teacher-traces-4bit" \
      "${push_args[@]}" \
      "$@"
    ;;
  unit2-push-traces|unit2-push-traces-4bit)
    if [[ "$target" == "unit2-push-traces-4bit" ]]; then
      name=mbpp-teacher-traces-4bit
    else
      name=mbpp-teacher-traces
    fi
    repo="${1:-}"
    if [[ -z "$repo" ]]; then
      if [[ -z "${HF_USER:-}" ]]; then
        echo "Pass the Hub dataset id, or set HF_USER." >&2
        exit 1
      fi
      repo="$HF_USER/$name"
    else
      shift
    fi
    run scripts/spark/push_traces.py \
      --dataset "$OUT/$name" \
      --push-to "$repo" \
      "$@"
    ;;
  unit2-sft-smoke)
    run scripts/unit2/train_sft.py \
      --dataset training-agents-course/mbpp-teacher-traces \
      --output-dir "$OUT/unit2-sft-smoke" \
      --max-steps 1 --run-name unit2-sft-smoke \
      "$@"
    ;;
  unit2-sft)
    mapfile -t push_args < <(push_if_requested unit2-sft "$@")
    run scripts/unit2/train_sft.py \
      --dataset training-agents-course/mbpp-teacher-traces \
      --output-dir "$OUT/unit2-sft" \
      --run-name unit2-sft \
      "${push_args[@]}" \
      "$@"
    ;;
  unit2-sft-local)
    mapfile -t push_args < <(push_if_requested unit2-sft "$@")
    run scripts/unit2/train_sft.py \
      --dataset "$OUT/mbpp-teacher-traces" \
      --output-dir "$OUT/unit2-sft" \
      --run-name unit2-sft \
      "${push_args[@]}" \
      "$@"
    ;;
  unit2-sft-4bit)
    mapfile -t push_args < <(push_if_requested unit2-sft-4bit "$@")
    run scripts/unit2/train_sft.py \
      --dataset "$OUT/mbpp-teacher-traces-4bit" \
      --output-dir "$OUT/unit2-sft-4bit" \
      --run-name unit2-sft-4bit \
      "${push_args[@]}" \
      "$@"
    ;;
  unit2-sft-1epoch)
    mapfile -t push_args < <(push_if_requested unit2-sft-1epoch "$@")
    run scripts/unit2/train_sft.py \
      --dataset training-agents-course/mbpp-teacher-traces \
      --output-dir "$OUT/unit2-sft-1epoch" \
      --epochs 1 --run-name sft-1-epoch \
      "${push_args[@]}" \
      "$@"
    ;;
  unit2-push-sft|unit2-push-sft-4bit|unit3-push-distill|unit3-push-distill-env|unit4-push-grpo|unit4-push-sft-grpo)
    case "$target" in
      unit2-push-sft) name=unit2-sft ;;
      unit2-push-sft-4bit)
        if [[ -f "$OUT/unit2-sft-4bit/config.json" ]]; then
          name=unit2-sft-4bit
        else
          name=unit2-sft
        fi
        ;;
      unit3-push-distill)
        if [[ -f "$OUT/unit3-distill/config.json" ]]; then
          name=unit3-distill
        else
          name=unit3-distill-spark
        fi
        ;;
      unit3-push-distill-env) name=unit3-distill-env ;;
      unit4-push-grpo) name=unit4-grpo ;;
      unit4-push-sft-grpo) name=unit4-sft-grpo ;;
    esac
    repo="${1:-}"
    if [[ -z "$repo" ]]; then
      if [[ -z "${HF_USER:-}" ]]; then
        echo "Pass the Hub model id, or set HF_USER." >&2
        exit 1
      fi
      if [[ "$target" == "unit2-push-sft-4bit" ]]; then
        repo="$HF_USER/unit2-sft-4bit"
      elif [[ "$target" == "unit3-push-distill" ]]; then
        repo="$HF_USER/qwen3-1.7b-distill"
      else
        repo="$HF_USER/$name"
      fi
    else
      shift
    fi
    run scripts/spark/push_model.py \
      --model-dir "$OUT/$name" \
      --push-to "$repo" \
      "$@"
    ;;
  unit2-eval)
    run scripts/unit1/evaluate.py \
      --models Qwen/Qwen3-1.7B "$OUT/unit2-sft" \
      --tokenizer Qwen/Qwen3-1.7B \
      --num-samples 3 \
      "$@"
    ;;
  unit3-distill-smoke)
    run scripts/unit3/train_distill.py \
      --output-dir "$OUT/unit3-distill-smoke" \
      --max-steps 1 --run-name unit3-distill-smoke \
      "$@"
    ;;
  unit3-distill)
    mapfile -t push_args < <(push_if_requested qwen3-1.7b-distill "$@")
    run scripts/unit3/train_distill.py \
      --output-dir "$OUT/unit3-distill" \
      --run-name unit3-distill \
      "${push_args[@]}" \
      "$@"
    ;;
  unit3-distill-32b-4bit)
    mapfile -t push_args < <(push_if_requested qwen3-1.7b-distill "$@")
    run scripts/unit3/train_distill.py \
      --teacher Qwen/Qwen3-32B \
      --quantization 4bit \
      --output-dir "$OUT/unit3-distill-32b-4bit" \
      --run-name unit3-distill-32b-4bit \
      "${push_args[@]}" \
      "$@"
    ;;
  unit3-eval)
    run scripts/unit1/evaluate.py \
      --models Qwen/Qwen3-1.7B "$OUT/unit3-distill" \
      --tokenizer Qwen/Qwen3-1.7B \
      --num-samples 3 \
      "$@"
    ;;
  unit3-distill-env)
    mapfile -t push_args < <(push_if_requested unit3-distill-env "$@")
    run scripts/unit3/train_distill_env.py \
      --output-dir "$OUT/unit3-distill-env" \
      --run-name unit3-distill-env \
      "${push_args[@]}" \
      "$@"
    ;;
  unit3-data-first|unit3-data-episodes)
    if [[ "$target" == "unit3-data-first" ]]; then
      flags=(--first-turn --output-dir "$OUT/unit3-distill-data-first" --run-name unit3-distill-data-first-turn)
    else
      flags=(--output-dir "$OUT/unit3-distill-data-episodes" --run-name unit3-distill-data-env)
    fi
    echo "+ sudo -E uv run scripts/unit3/train_distill_data.py ${flags[*]} $*"
    echo "The data-analysis server drops each session to its own user, so this target runs as root."
    sudo -E env \
      PATH="$PATH" \
      HOME="$HOME" \
      UV_PYTHON="$UV_PYTHON" \
      UV_CACHE_DIR="${UV_CACHE_DIR:-/tmp/uv-cache-spark}" \
      uv run scripts/unit3/train_distill_data.py \
      "${flags[@]}" \
      "$@"
    ;;
  unit4-grpo-smoke)
    run scripts/unit4/train_grpo.py \
      --output-dir "$OUT/unit4-grpo-smoke" \
      --max-steps 1 --run-name unit4-grpo-smoke \
      "$@"
    ;;
  unit4-grpo)
    mapfile -t push_args < <(push_if_requested unit4-grpo "$@")
    run scripts/unit4/train_grpo.py \
      --output-dir "$OUT/unit4-grpo" \
      --run-name unit4-grpo \
      "${push_args[@]}" \
      "$@"
    ;;
  unit4-sft-grpo)
    mapfile -t push_args < <(push_if_requested unit4-sft-grpo "$@")
    run scripts/unit4/train_grpo.py \
      --model "$OUT/unit2-sft" \
      --output-dir "$OUT/unit4-sft-grpo" \
      --run-name unit4-sft-grpo \
      "${push_args[@]}" \
      "$@"
    ;;
  unit4-eval)
    run scripts/unit1/evaluate.py \
      --models Qwen/Qwen3-1.7B "$OUT/unit4-grpo" \
      --tokenizer Qwen/Qwen3-1.7B \
      --num-samples 3 \
      "$@"
    ;;
  unit4-retention)
    run scripts/unit1/evaluate_retention.py \
      --models Qwen/Qwen3-1.7B "$OUT/unit4-grpo" \
      --tokenizer Qwen/Qwen3-1.7B \
      "$@"
    ;;
  *)
    echo "Unknown target: $target" >&2
    usage
    exit 1
    ;;
esac
