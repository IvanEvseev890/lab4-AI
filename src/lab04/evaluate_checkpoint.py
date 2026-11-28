"""Evaluate a saved local checkpoint without retraining or network access."""

import argparse
import hashlib
import json
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
os.environ.setdefault("HF_HOME", str(PROJECT_ROOT / ".cache" / "huggingface"))
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import torch
from transformers import AutoModelForTokenClassification, AutoTokenizer

from .build_data import load_corpus
from .metrics import grouped_bootstrap
from .scibert import ID2LABEL, LABEL2ID, LABELS, evaluate_model, prepare


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data", default="data/synthetic_records.jsonl")
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    config = json.loads(Path(args.config).read_text(encoding="utf-8"))
    data_path = Path(args.data)
    checkpoint = Path(args.checkpoint)
    records = [record for record in load_corpus(data_path)
               if record["split"] == args.split]
    if not records:
        raise ValueError(f"No records in split {args.split}")

    torch.set_num_threads(config["threads"])
    tokenizer = AutoTokenizer.from_pretrained(
        config["model_name"], revision=config["revision"],
        use_fast=True, local_files_only=True,
    )
    model = AutoModelForTokenClassification.from_pretrained(
        config["model_name"], revision=config["revision"],
        num_labels=len(LABELS), label2id=LABEL2ID, id2label=ID2LABEL,
        local_files_only=True,
    )
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    result, predictions = evaluate_model(
        model, prepare(records, tokenizer, config["max_length"]),
        config["batch_size"], torch.device("cpu"),
    )
    result["bootstrap_micro_f1"] = grouped_bootstrap(
        records, predictions, repeats=400, seed=config["seed"]
    )
    with checkpoint.open("rb") as stream:
        checkpoint_sha256 = hashlib.file_digest(stream, "sha256").hexdigest()
    result.update({
        "system": config["model_name"],
        "split": args.split,
        "record_count": len(records),
        "config": config,
        "data_sha256": hashlib.sha256(data_path.read_bytes()).hexdigest(),
        "checkpoint_sha256": checkpoint_sha256,
    })
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n",
                      encoding="utf-8")
    print(json.dumps({
        "split": args.split,
        "micro": result["micro"],
        "error_count": len(result["errors"]),
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()