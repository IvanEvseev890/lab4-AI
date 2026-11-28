"""Full RuBERT fine-tuning on synthetic word-level BIO labels."""

import argparse
import hashlib
import json
from pathlib import Path

import torch

from .build_data import load_corpus
from .scibert import train


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/rubert.json")
    parser.add_argument("--data", default="data/synthetic_records.jsonl")
    parser.add_argument("--output", default="reports/rubert-test.json")
    parser.add_argument("--checkpoint", default="runs/rubert/full-25ep.pt")
    args = parser.parse_args()
    config = json.loads(Path(args.config).read_text(encoding="utf-8"))
    data_path = Path(args.data)
    records = load_corpus(data_path)
    result, state = train(config, records)
    result["data_sha256"] = hashlib.sha256(data_path.read_bytes()).hexdigest()
    checkpoint = Path(args.checkpoint)
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    torch.save(state, checkpoint)
    with checkpoint.open("rb") as stream:
        result["checkpoint_sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({
        "system": result["system"], "best_epoch": result["best_epoch"],
        "validation_f1": result["best_validation_micro_f1"],
        "test_micro": result["micro"], "test_macro": result["macro"],
        "token_accuracy": result["token_accuracy"],
    }, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
