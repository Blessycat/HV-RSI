"""Sanity-check the public Qwen3 / GSM8K inputs before starting Ray."""
import argparse
import hashlib
import json
import os
from pathlib import Path


def inspect_split(path, split, score):
    import pyarrow.parquet as pq

    parquet = pq.ParquetFile(path)
    count = parquet.metadata.num_rows
    if count < (24 if split == "train" else 1):
        raise ValueError(f"{path}: too few examples ({count})")
    first = next(parquet.iter_batches(batch_size=24)).to_pylist()
    for row in first:
        if (row["data_source"] != "openai/gsm8k" or row["extra_info"]["split"] != split
                or row["prompt"][-1]["role"] != "user" or "####" not in row["prompt"][-1]["content"]
                or row["reward_model"]["style"] != "rule"):
            raise ValueError(f"{path}: expected veRL GSM8K rows")
        # Check *reference answers* against the installed strict scorer, never
        # feed these answers to the rollout model or count this as training.
        if score(row["extra_info"]["answer"], row["reward_model"]["ground_truth"]) != 1:
            raise ValueError(f"{path}: reference answer does not match its label")
    with path.open("rb") as f:
        return {"rows": count, "sha256": hashlib.file_digest(f, "sha256").hexdigest()}


def download():
    from huggingface_hub import snapshot_download
    snapshot_download("Qwen/Qwen3-0.6B", revision="c1899de289a04d12100db370d81485cdf75e47ca",
                      local_dir=os.environ["MODEL_PATH"],
                      allow_patterns=["*.json", "*.safetensors", "*.txt", "*.jinja", "*.model", "LICENSE"])


def main(manifest=None):
    from safetensors import safe_open
    from transformers import AutoTokenizer
    from verl.utils.reward_score.gsm8k import compute_score

    model = Path(os.environ["MODEL_PATH"])
    with safe_open(model / "model.safetensors", framework="pt", device="cpu") as weights:
        if not weights.keys():
            raise ValueError("No model weights")
    tokenizer = AutoTokenizer.from_pretrained(str(model), local_files_only=True, trust_remote_code=False)
    tokenizer.apply_chat_template([{"role": "user", "content": "1 + 2?"}], tokenize=True,
                                  add_generation_prompt=True, enable_thinking=False)
    report = {"model": str(model), "dataset": "openai/gsm8k",
              "train": inspect_split(Path(os.environ["TRAIN_FILE"]), "train", compute_score),
              "test": inspect_split(Path(os.environ["VAL_FILE"]), "test", compute_score)}
    text = json.dumps(report, indent=2)
    (manifest or model.parent / "inputs.json").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--download", action="store_true", help="download the pinned Qwen3 weights and tokenizer")
    parser.add_argument("--manifest", type=Path)
    args = parser.parse_args()
    if args.download:
        download()
    else:
        main(args.manifest)
