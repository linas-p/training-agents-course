# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "datasets==5.2.0",
# ]
# ///

"""Upload a traces directory written by generate_traces.py --output.

The generate script can push in the same run with --push-to. Use this after the
dataset is already on disk:

    uv run scripts/spark/push_traces.py \
      --dataset outputs/mbpp-teacher-traces-4bit \
      --push-to linas-p/mbpp-teacher-traces-4bit
"""

import argparse
import json
import re

from datasets import load_from_disk

SECRET_PATTERN = re.compile(
    r"hf_[A-Za-z0-9]{30,}|sk-[A-Za-z0-9_-]{20,}|ghp_[A-Za-z0-9]{30,}|AKIA[0-9A-Z]{16}|-----BEGIN [A-Z ]*PRIVATE KEY-----"
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Push a local traces directory to the Hugging Face Hub.")
    parser.add_argument("--dataset", required=True, help="Directory written by generate_traces.py --output.")
    parser.add_argument("--push-to", required=True, help="Private Hub dataset id, for example <you>/mbpp-teacher-traces-4bit.")
    args = parser.parse_args()

    dataset = load_from_disk(args.dataset)
    if any(SECRET_PATTERN.search(json.dumps(row["messages"])) for row in dataset):
        raise RuntimeError("possible secret in the traces, not pushing")
    dataset.push_to_hub(args.push_to, private=True)
    print(f"[traces] pushed {len(dataset)} traces from {args.dataset} to {args.push_to} (private)", flush=True)


if __name__ == "__main__":
    main()
