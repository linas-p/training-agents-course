# Run the course on an NVIDIA DGX Spark

The course pages launch every exercise with `hf jobs uv run` on a discrete L4, A100 or H200. This page runs those same scripts on a local NVIDIA DGX Spark: a GB10 Grace Blackwell chip, ARM64, CUDA 13, and 128 GB of memory shared by the CPU and the GPU.

The Spark this was written on reports:

- GPU `NVIDIA GB10`, compute capability 12.1
- Driver 580 (CUDA 13.0), `nvcc` 13.0
- About 121 GiB of unified memory (`nvidia-smi` prints `Not Supported` in the memory column, because there is no separate framebuffer)

`scripts/local_spark.py` is loaded only when you run a script from this checkout. A Hugging Face Job uploads one file and does not have that module, so the Jobs path keeps the course defaults.

## One-time setup

From the repository root:

```bash
uv --version          # 0.13 or newer
python3 --version     # 3.12
nvidia-smi            # NVIDIA GB10
```

Pin uv to CPython 3.12. That is the interpreter the pinned wheels were checked with.

```bash
export UV_PYTHON=3.12
```

Log in only if you want to push a model or a dataset. The commands below keep every artifact under `outputs/` and do not need a token.

```bash
hf auth login
hf auth whoami
```

Check that PyTorch and vLLM see the GPU. The first run downloads the wheels (several GB) into the uv cache.

```bash
./scripts/spark/run.sh check
```

That is two scripts:

```bash
uv run scripts/spark/check_torch.py    # torch==2.15.0, the Unit 2 pin, bf16 matmul
uv run scripts/spark/check_vllm.py     # vllm==0.35.0, the eval and RL pin
```

`check_torch.py` should print `torch 2.15.0+cu132`, `NVIDIA GB10`, and `bf16 matmul ok`. `check_vllm.py` should print `vllm 0.35.0` and the same GPU. vLLM 0.35 pins `torch==2.14.0` in its own environment. Unit 2's SFT script keeps `torch==2.15.0` in a separate environment. uv does not mix them.

## How local runs differ

The GB10's memory is one pool. vLLM's default `--gpu-memory-utilization 0.9` would reserve most of the machine the desktop is also using. On a Spark the eval scripts pass a lower fraction, and a context cap (`8192` for the 1.7B and 8B models, `16384` for a 32B teacher). Training still asks vLLM for the same number of GiB the course uses on an 80 GB A100: `0.25` of that card is 20 GiB, which is about `0.16` of the Spark.

Before a large run, look at what is free:

```bash
free -h
```

Leave roughly 20 GiB for the OS. vLLM also checks the free memory CUDA reports, which on a GB10 can be lower than the `available` column while the page cache is still counted there. The scripts stay under that CUDA number. A 32B bf16 teacher is about 64 GiB of weights, so generate traces when the machine is otherwise idle. Close browsers and other GPU programs first. If the log prints `WARNING: that pool is under 70 GiB`, the teacher will not fit until more memory is free.

The vLLM 0.35 wheel's default attention backend on this GPU is FlashAttention, and that build's PTX is newer than driver 580 (`cudaErrorUnsupportedPtxVersion` in `vllm_server.log`). Eager mode does not replace that kernel. Spark launches pass `--attention-backend TRITON_ATTN` so Triton compiles attention with the local CUDA toolchain. Colocated training (Units 3 and 4) uses the same backend inside `vllm.LLM`. `SPARK_VLLM_ATTENTION_BACKEND=auto` restores vLLM's own choice.

Overrides, if a run refuses to start or you want eager mode while you debug:

```bash
export SPARK_VLLM_GPU_MEMORY_UTILIZATION=0.30
export SPARK_VLLM_ATTENTION_BACKEND=TRITON_ATTN   # or auto, or FLASHINFER
export SPARK_VLLM_EXTRA_ARGS="--enforce-eager"    # appended last, so it overrides
export SPARK_PYTORCH_MEMORY_FRACTION=0.80   # cap for a training process
```

Curves print in the log every few steps. `--trackio-space-id <you>/training-agents-course-trackio` still sends them to a private Space when you want the dashboard from the course.

Checkpoints are written to the directory you pass as `--output-dir`. Pass `--tokenizer Qwen/Qwen3-1.7B` when you evaluate a fine-tuned checkpoint. Training does not change the tokenizer, and vLLM's transformers build reads the base tokenizer reliably.

## Launcher

`./scripts/spark/run.sh` with no arguments lists every target. Extra arguments are appended to the script. `OUT` changes the artifact directory (default `outputs/`).

```bash
./scripts/spark/run.sh unit1-smoke
./scripts/spark/run.sh unit2-sft --epochs 1
OUT=/data/course ./scripts/spark/run.sh unit4-grpo
```

The sections below are the same commands without the wrapper, so you can change them. Run them from the repository root with `UV_PYTHON=3.12`. Scripts that start the local coding environment stop it on the way out, so port 8001 is free for the next run.

## Unit 1 — baseline

Smoke test, two problems, one sample, one trajectory printed:

```bash
uv run scripts/unit1/evaluate.py \
  --models Qwen/Qwen3-1.7B \
  --num-problems 2 --num-samples 1 --print-samples 1
```

```bash
./scripts/spark/run.sh unit1-smoke
```

Full baseline. The course score for Qwen3-1.7B lands around 0.46 to 0.52.

```bash
uv run scripts/unit1/evaluate.py \
  --models Qwen/Qwen3-1.7B \
  --num-samples 3
```

```bash
./scripts/spark/run.sh unit1
```

Thinking turned on, one sample per problem:

```bash
uv run scripts/unit1/evaluate.py \
  --models Qwen/Qwen3-1.7B \
  --num-samples 1 --enable-thinking --max-tokens 8192
```

```bash
./scripts/spark/run.sh unit1-thinking
```

GSM8K retention, no tools. The default is the first 500 test problems.

```bash
uv run scripts/unit1/evaluate_retention.py \
  --models Qwen/Qwen3-1.7B
```

```bash
./scripts/spark/run.sh unit1-retention
```

## Unit 2 — traces, then SFT

The published traces are the same ones the course trains on. Training on them skips the 32B teacher:

```bash
uv run scripts/unit2/train_sft.py \
  --dataset training-agents-course/mbpp-teacher-traces \
  --output-dir outputs/unit2-sft \
  --run-name unit2-sft
```

```bash
./scripts/spark/run.sh unit2-sft
```

One optimizer step, to prove the stack, before the full two epochs:

```bash
uv run scripts/unit2/train_sft.py \
  --dataset training-agents-course/mbpp-teacher-traces \
  --output-dir outputs/unit2-sft-smoke \
  --max-steps 1 --run-name unit2-sft-smoke
```

```bash
./scripts/spark/run.sh unit2-sft-smoke
```

One epoch, the comparison from the hands-on page:

```bash
uv run scripts/unit2/train_sft.py \
  --dataset training-agents-course/mbpp-teacher-traces \
  --output-dir outputs/unit2-sft-1epoch \
  --epochs 1 --run-name sft-1-epoch
```

```bash
./scripts/spark/run.sh unit2-sft-1epoch
```

Generate the traces yourself. Qwen3-32B in bf16 needs a quiet machine. `--quantization 4bit` keeps that same checkpoint and packs the weights to NVFP4 while vLLM loads them, which is the faster 32B path on this GB10. The dataset is saved with `save_to_disk`.

```bash
uv run scripts/unit2/generate_traces.py \
  --teacher Qwen/Qwen3-32B \
  --samples-per-problem 4 \
  --output outputs/mbpp-teacher-traces
```

```bash
./scripts/spark/run.sh unit2-traces
```

A single problem, to see the teacher come up:

```bash
uv run scripts/unit2/generate_traces.py \
  --teacher Qwen/Qwen3-32B \
  --num-problems 1 --samples-per-problem 1 \
  --output outputs/mbpp-teacher-traces-smoke
```

```bash
./scripts/spark/run.sh unit2-traces-smoke
```

The same run with 4-bit weights:

```bash
uv run scripts/unit2/generate_traces.py \
  --teacher Qwen/Qwen3-32B \
  --quantization 4bit \
  --samples-per-problem 4 \
  --output outputs/mbpp-teacher-traces-4bit
```

```bash
./scripts/spark/run.sh unit2-traces-4bit
./scripts/spark/run.sh unit2-traces-smoke-4bit
```

`--push-to` uploads the same traces as a private Hub dataset. It can be passed together with `--output`. `--push-from` uploads a directory that is already on disk and does not start the teacher.

```bash
uv run scripts/unit2/generate_traces.py \
  --teacher Qwen/Qwen3-32B \
  --quantization 4bit \
  --samples-per-problem 4 \
  --output outputs/mbpp-teacher-traces-4bit \
  --push-to <you>/mbpp-teacher-traces-4bit
```

```bash
uv run scripts/unit2/generate_traces.py \
  --push-from outputs/mbpp-teacher-traces-4bit \
  --push-to <you>/mbpp-teacher-traces-4bit
```

```bash
HF_USER=<you> ./scripts/spark/run.sh unit2-traces-4bit
./scripts/spark/run.sh unit2-push-traces-4bit <you>/mbpp-teacher-traces-4bit
```

`4bit` is NVFP4 weight-only (`--quantization nvfp4_weight_only`). Activations stay bf16. On this GB10 the Spark launcher also passes `--linear-backend b12x`. vLLM's automatic choice here is Marlin, and that kernel's PTX is rejected by driver 580 (`cudaErrorUnsupportedPtxVersion` in `vllm_server.log`). Omit the flag to keep the course bf16 teacher. SFT reads either dataset the same way. Point `--dataset` at `outputs/mbpp-teacher-traces-4bit` when you train on the 4-bit traces.

Train on that local directory:

```bash
uv run scripts/unit2/train_sft.py \
  --dataset outputs/mbpp-teacher-traces \
  --output-dir outputs/unit2-sft \
  --run-name unit2-sft
```

```bash
./scripts/spark/run.sh unit2-sft-local
```

Train on the 4-bit traces and keep that checkpoint separate:

```bash
uv run scripts/unit2/train_sft.py \
  --dataset outputs/mbpp-teacher-traces-4bit \
  --output-dir outputs/unit2-sft-4bit \
  --run-name unit2-sft-4bit
```

```bash
./scripts/spark/run.sh unit2-sft-4bit
```

`--push-to` uploads the saved model as a private Hub repo and still writes `--output-dir`. `--push-from` uploads a directory that is already on disk and does not train.

```bash
uv run scripts/unit2/train_sft.py \
  --dataset outputs/mbpp-teacher-traces-4bit \
  --output-dir outputs/unit2-sft \
  --run-name unit2-sft \
  --push-to <you>/unit2-sft-4bit
```

```bash
uv run scripts/unit2/train_sft.py \
  --push-from outputs/unit2-sft \
  --push-to <you>/unit2-sft-4bit
```

```bash
./scripts/spark/run.sh unit2-push-sft-4bit <you>/unit2-sft-4bit
```

`unit2-push-sft-4bit` uploads `outputs/unit2-sft-4bit` when that directory exists. Otherwise it uploads `outputs/unit2-sft`. The same upload works for the other local checkpoints: `unit2-push-sft`, `unit3-push-distill`, `unit3-push-distill-env`, `unit4-push-grpo`, and `unit4-push-sft-grpo`. `HF_USER=<you>` makes the full training targets pass `--push-to` as well.

Evaluate the base model and the SFT checkpoint in one process. Read the `[compare]` line.

```bash
uv run scripts/unit1/evaluate.py \
  --models Qwen/Qwen3-1.7B outputs/unit2-sft \
  --tokenizer Qwen/Qwen3-1.7B \
  --num-samples 3
```

```bash
./scripts/spark/run.sh unit2-eval
```

To compare two checkpoints, add the second directory to `--models`.

## Unit 3 — distillation

First turn, the hands-on run (150 steps, teacher Qwen3-8B). Qwen3-32B is also selectable. `--quantization 4bit` loads that teacher in 4-bit so it fits next to the student:

```bash
uv run scripts/unit3/train_distill.py \
  --output-dir outputs/unit3-distill \
  --run-name unit3-distill
```

```bash
./scripts/spark/run.sh unit3-distill
```

```bash
uv run scripts/unit3/train_distill.py \
  --teacher Qwen/Qwen3-32B \
  --quantization 4bit \
  --output-dir outputs/unit3-distill-32b-4bit \
  --run-name unit3-distill-32b-4bit
```

```bash
./scripts/spark/run.sh unit3-distill-32b-4bit
```

`--push-to` uploads the saved model as a private Hub repo and still writes `--output-dir`. `--push-from` uploads a directory that is already on disk and does not train. A Spark run can keep the checkpoint in `outputs/unit3-distill-spark`.

```bash
uv run scripts/unit3/train_distill.py \
  --output-dir outputs/unit3-distill-spark \
  --run-name unit3-distill \
  --push-to <you>/qwen3-1.7b-distill
```

```bash
uv run scripts/unit3/train_distill.py \
  --push-from outputs/unit3-distill-spark \
  --push-to <you>/qwen3-1.7b-distill
```

```bash
./scripts/spark/run.sh unit3-push-distill <you>/qwen3-1.7b-distill
```

`unit3-push-distill` uploads `outputs/unit3-distill` when that directory contains a checkpoint. Otherwise it uploads `outputs/unit3-distill-spark`.

One step:

```bash
uv run scripts/unit3/train_distill.py \
  --output-dir outputs/unit3-distill-smoke \
  --max-steps 1 --run-name unit3-distill-smoke
```

```bash
./scripts/spark/run.sh unit3-distill-smoke
```

The shorter run from the hands-on page is the same command with `--max-steps 75` and another `--output-dir`.

Evaluate:

```bash
uv run scripts/unit1/evaluate.py \
  --models Qwen/Qwen3-1.7B outputs/unit3-distill \
  --tokenizer Qwen/Qwen3-1.7B \
  --num-samples 3
```

```bash
./scripts/spark/run.sh unit3-eval
```

Whole episodes in the coding environment. This is the long run (on the order of a couple of hours on an A100; the Spark is a different clock).

```bash
uv run scripts/unit3/train_distill_env.py \
  --output-dir outputs/unit3-distill-env \
  --run-name unit3-distill-env
```

```bash
./scripts/spark/run.sh unit3-distill-env
```

### Data-analysis episodes

`scripts/unit3/train_distill_data.py` starts OpenEnv's data-analysis server. That server has to run as root so each session can drop to its own unprivileged user. The script refuses to start otherwise. The launcher uses `sudo -E` and a separate uv cache under `/tmp/uv-cache-spark`, so root does not take ownership of your normal uv cache.

The checkpoint is written to `<output-dir>/final`, which is what the script already does on a Job. `--experiment` also runs `scripts/unit5/evaluate_data.py`. That file is not in this checkout (Units 5 to 7 are not published here), so run the two trainings separately.

First turn:

```bash
sudo -E env PATH="$PATH" HOME="$HOME" UV_PYTHON=3.12 \
  UV_CACHE_DIR=/tmp/uv-cache-spark \
  uv run scripts/unit3/train_distill_data.py \
  --first-turn \
  --output-dir outputs/unit3-distill-data-first \
  --run-name unit3-distill-data-first-turn
```

```bash
./scripts/spark/run.sh unit3-data-first
```

Whole episodes:

```bash
sudo -E env PATH="$PATH" HOME="$HOME" UV_PYTHON=3.12 \
  UV_CACHE_DIR=/tmp/uv-cache-spark \
  uv run scripts/unit3/train_distill_data.py \
  --output-dir outputs/unit3-distill-data-episodes \
  --run-name unit3-distill-data-env
```

```bash
./scripts/spark/run.sh unit3-data-episodes
```

`--max-steps` defaults to 28. A smoke run is `--max-steps 1` added at the end of the launcher command.

## Unit 4 — GRPO

One step:

```bash
uv run scripts/unit4/train_grpo.py \
  --output-dir outputs/unit4-grpo-smoke \
  --max-steps 1 --run-name unit4-grpo-smoke
```

```bash
./scripts/spark/run.sh unit4-grpo-smoke
```

The hands-on run, 150 steps from Qwen3-1.7B:

```bash
uv run scripts/unit4/train_grpo.py \
  --output-dir outputs/unit4-grpo \
  --run-name unit4-grpo
```

```bash
./scripts/spark/run.sh unit4-grpo
```

Start from your Unit 2 checkpoint:

```bash
uv run scripts/unit4/train_grpo.py \
  --model outputs/unit2-sft \
  --output-dir outputs/unit4-sft-grpo \
  --run-name unit4-sft-grpo
```

```bash
./scripts/spark/run.sh unit4-sft-grpo
```

Or from the course checkpoint: `--model training-agents-course/qwen3-1.7b-sft`.

Evaluate, then the GSM8K retention check:

```bash
uv run scripts/unit1/evaluate.py \
  --models Qwen/Qwen3-1.7B outputs/unit4-grpo \
  --tokenizer Qwen/Qwen3-1.7B \
  --num-samples 3
```

```bash
./scripts/spark/run.sh unit4-eval
```

```bash
uv run scripts/unit1/evaluate_retention.py \
  --models Qwen/Qwen3-1.7B outputs/unit4-grpo \
  --tokenizer Qwen/Qwen3-1.7B
```

```bash
./scripts/spark/run.sh unit4-retention
```

## Order that matches the course

1. `check`, then `unit1-smoke`, then `unit1`.
2. `unit2-sft` (or `unit2-traces` and then `unit2-sft-local`), then `unit2-eval`.
3. `unit3-distill`, then `unit3-eval`. `unit3-distill-env` and the data-analysis targets are the longer variants.
4. `unit4-grpo`, then `unit4-eval` and `unit4-retention`.

## If a run fails

- **`vLLM server ... never came up`.** Read `vllm_server.log` in the working directory. The usual Spark cause is a memory fraction larger than the memory that is free right now. Lower `SPARK_VLLM_GPU_MEMORY_UTILIZATION` or free memory. The scripts already set `VLLM_USE_FLASHINFER_SAMPLER=0` and `VLLM_USE_DEEP_GEMM=0`, which is what the Jobs image needs and what works on this GPU. `cudaErrorUnsupportedPtxVersion` or `the provided PTX was compiled with an unsupported toolchain` means the attention kernel does not match this driver. Keep `SPARK_VLLM_ATTENTION_BACKEND=TRITON_ATTN` (the default on a Spark). `--enforce-eager` does not fix that error.
- **The desktop freezes during startup.** Stop the run. A GB10 allocation can push the OS into swap because GPU memory is host memory. Keep `SPARK_PYTORCH_MEMORY_FRACTION` at `0.80` or lower, and do not raise the vLLM fraction until `free -h` shows a large `available` column.
- **The 32B teacher does not fit.** Use `unit2-traces-4bit` (`--quantization 4bit`), or train on `training-agents-course/mbpp-teacher-traces` (`unit2-sft`). Generating traces is optional.
- **`refusing to start: the environment server must run as root`.** That is `train_distill_data.py`. Use `unit3-data-first` or `unit3-data-episodes`.
- **A fine-tuned model scores far below the base model and its tool calls are broken.** Evaluate again with `--tokenizer Qwen/Qwen3-1.7B`.
- **Package resolution fails after you edit a pin.** The headers pin the versions the course ran. vLLM 0.35 and the Unit 2 script want different PyTorch builds, on purpose, in different uv environments.

Pushing is still available. Add `--push-to <you>/qwen3-1.7b-sft` (and `--trackio-space-id` when you want the Space). The local directory is written either way. After training, `--push-from` uploads the saved model, for example `--push-from outputs/unit3-distill-spark --push-to <you>/qwen3-1.7b-distill`.
