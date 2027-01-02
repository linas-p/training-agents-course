# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "huggingface_hub>=1.0",
# ]
# ///

"""Upload a model directory written by a local training run.

The training scripts can push in the same run with --push-to. Use this after the
checkpoint is already on disk:

    uv run scripts/spark/push_model.py \
      --model-dir outputs/unit3-distill-spark \
      --push-to linas-p/qwen3-1.7b-distill
"""

import argparse
import json
import re
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download

SECRET_PATTERN = re.compile(
    r"hf_[A-Za-z0-9]{30,}|sk-[A-Za-z0-9_-]{20,}|ghp_[A-Za-z0-9]{30,}|AKIA[0-9A-Z]{16}|-----BEGIN [A-Z ]*PRIVATE KEY-----"
)
TEXT_SUFFIXES = {".json", ".txt", ".md", ".jinja", ".py"}


def scan_for_secrets(model_dir: Path) -> None:
    for path in model_dir.rglob("*"):
        if not path.is_file() or path.suffix not in TEXT_SUFFIXES:
            continue
        text = path.read_text(errors="ignore")
        if SECRET_PATTERN.search(text):
            raise RuntimeError(f"possible secret in {path}, not pushing")


def make_servable_by_vllm(repo_id: str, base_model: str) -> None:
    """Copy the base tokenizer files and add a top-level rope_theta for vLLM."""
    api = HfApi()
    for name in ("tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt"):
        try:
            path = hf_hub_download(base_model, name)
        except Exception:
            continue
        api.upload_file(path_or_fileobj=path, path_in_repo=name, repo_id=repo_id)
    config = json.loads(Path(hf_hub_download(repo_id, "config.json")).read_text())
    rope = config.get("rope_parameters") or {}
    if "rope_theta" not in config and "rope_theta" in rope:
        config["rope_theta"] = rope["rope_theta"]
        api.upload_file(
            path_or_fileobj=json.dumps(config, indent=2).encode(), path_in_repo="config.json", repo_id=repo_id
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Push a local model directory to the Hugging Face Hub.")
    parser.add_argument("--model-dir", required=True, help="Directory written by a training script's --output-dir.")
    parser.add_argument("--push-to", required=True, help="Private Hub model id, for example <you>/qwen3-1.7b-distill.")
    parser.add_argument("--base-model", default="Qwen/Qwen3-1.7B", help="Base model whose tokenizer files vLLM expects.")
    args = parser.parse_args()

    model_dir = Path(args.model_dir)
    if not (model_dir / "config.json").is_file():
        raise SystemExit(f"{model_dir} is not a saved model directory")
    scan_for_secrets(model_dir)

    api = HfApi()
    if not api.repo_exists(args.push_to, repo_type="model"):
        api.create_repo(args.push_to, repo_type="model", private=True)
    elif not api.model_info(args.push_to).private:
        raise RuntimeError(f"{args.push_to} exists and is public: not pushing")
    api.upload_folder(folder_path=str(model_dir), repo_id=args.push_to, repo_type="model")
    make_servable_by_vllm(args.push_to, args.base_model)
    print(f"[model] pushed {model_dir} to {args.push_to} (private)", flush=True)


if __name__ == "__main__":
    main()
