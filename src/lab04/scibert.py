"""Train SciBERT or RuBERT for BIO token classification.

Only the pinned public model weights are downloaded. All examples remain local.
"""

import argparse
import hashlib
import json
import os
import platform
import random
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
os.environ.setdefault("HF_HOME", str(PROJECT_ROOT / ".cache" / "huggingface"))
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

import numpy as np
import torch
import transformers
from torch.utils.data import DataLoader, TensorDataset
from transformers import AutoModelForTokenClassification, AutoTokenizer

from . import LABELS
from .alignment import align_labels, first_subtoken_positions
from .build_data import load_corpus
from .metrics import grouped_bootstrap, score
from .schema import decode_bio

LABEL2ID = {label: index for index, label in enumerate(LABELS)}
ID2LABEL = {index: label for index, label in enumerate(LABELS)}


def prepare(records, tokenizer, max_length):
    prepared = []
    for record in records:
        words = [token["text"] for token in record["tokens"]]
        encoded = tokenizer(
            words, is_split_into_words=True, truncation=True,
            padding="max_length", max_length=max_length,
        )
        word_ids = encoded.word_ids()
        positions = first_subtoken_positions(word_ids)
        if len(positions) != len(words):
            raise ValueError(f"Truncation or lost words in {record['id']}")
        prepared.append({
            "record": record,
            "input_ids": encoded["input_ids"],
            "attention_mask": encoded["attention_mask"],
            "labels": align_labels(record["bio_labels"], word_ids, LABEL2ID),
            "first_positions": positions,
        })
    return prepared


def _batch_tensors(prepared):
    return TensorDataset(
        torch.tensor([item["input_ids"] for item in prepared], dtype=torch.long),
        torch.tensor([item["attention_mask"] for item in prepared], dtype=torch.long),
        torch.tensor([item["labels"] for item in prepared], dtype=torch.long),
    )


def evaluate_model(model, prepared, batch_size, device):
    model.eval()
    predictions = {}
    correct = total = 0
    dataset = _batch_tensors(prepared)
    offset = 0
    for input_ids, attention_mask, _ in DataLoader(dataset, batch_size=batch_size):
        with torch.no_grad():
            logits = model(
                input_ids=input_ids.to(device),
                attention_mask=attention_mask.to(device),
            ).logits
        ids = logits.argmax(dim=-1).cpu().tolist()
        for row in ids:
            item = prepared[offset]
            offset += 1
            word_labels = [ID2LABEL[row[position]] for position in item["first_positions"]]
            gold_labels = item["record"]["bio_labels"]
            correct += sum(a == b for a, b in zip(word_labels, gold_labels))
            total += len(gold_labels)
            predictions[item["record"]["id"]] = decode_bio(
                item["record"]["text"], item["record"]["tokens"], word_labels
            )
    records = [item["record"] for item in prepared]
    result = score(
        {record["id"]: record["entities"] for record in records},
        predictions,
    )
    result["token_accuracy"] = correct / total if total else 0.0
    return result, predictions


def train(config, records):
    seed = config["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(config["threads"])
    torch.set_num_interop_threads(1)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tokenizer = AutoTokenizer.from_pretrained(
        config["model_name"], revision=config["revision"], use_fast=True
    )
    if not tokenizer.is_fast:
        raise ValueError("Fast tokenizer with word_ids() is required")
    model = AutoModelForTokenClassification.from_pretrained(
        config["model_name"], revision=config["revision"],
        num_labels=len(LABELS), label2id=LABEL2ID, id2label=ID2LABEL,
    )
    model.to(device)
    train_mode = config["train_mode"]
    if train_mode not in ("classifier_only", "full"):
        raise ValueError(f"Unsupported train_mode: {train_mode}")
    if train_mode == "classifier_only":
        for parameter in model.base_model.parameters():
            parameter.requires_grad = False
    trainable = [(name, parameter) for name, parameter in model.named_parameters()
                 if parameter.requires_grad]
    optimizer = torch.optim.AdamW(
        [parameter for _, parameter in trainable],
        lr=config["learning_rate"], weight_decay=config["weight_decay"],
    )

    split = {
        part: prepare([record for record in records if record["split"] == part],
                      tokenizer, config["max_length"])
        for part in ("train", "val", "test")
    }
    generator = torch.Generator().manual_seed(seed)
    loader = DataLoader(
        _batch_tensors(split["train"]), batch_size=config["batch_size"],
        shuffle=True, generator=generator,
    )
    best_f1, best_epoch, best_state = -1.0, None, None
    history = []
    started = time.perf_counter()
    for epoch in range(1, config["epochs"] + 1):
        model.train()
        if train_mode == "classifier_only":
            model.base_model.eval()
        losses = []
        for input_ids, attention_mask, labels in loader:
            optimizer.zero_grad()
            outputs = model(
                input_ids=input_ids.to(device),
                attention_mask=attention_mask.to(device),
                labels=labels.to(device),
            )
            outputs.loss.backward()
            torch.nn.utils.clip_grad_norm_(
                [parameter for _, parameter in trainable],
                config["gradient_clip_norm"],
            )
            optimizer.step()
            losses.append(outputs.loss.item())
        validation, _ = evaluate_model(
            model, split["val"], config["batch_size"], device
        )
        f1 = validation["micro"]["f1"]
        history.append({
            "epoch": epoch, "train_loss": sum(losses) / len(losses),
            "validation_micro_f1": f1,
            "validation_token_accuracy": validation["token_accuracy"],
        })
        print(json.dumps(history[-1], ensure_ascii=False), flush=True)
        if f1 > best_f1:
            best_f1, best_epoch = f1, epoch
            best_state = {
                name: parameter.detach().cpu().clone()
                for name, parameter in trainable
            }
    with torch.no_grad():
        for name, parameter in trainable:
            parameter.copy_(best_state[name].to(device))
    elapsed = time.perf_counter() - started

    test_result, predictions = evaluate_model(
        model, split["test"], config["batch_size"], device
    )
    test_records = [item["record"] for item in split["test"]]
    test_result["bootstrap_micro_f1"] = grouped_bootstrap(
        test_records, predictions, repeats=400, seed=seed
    )
    test_result.update({
        "system": ("SciBERT classifier-only" if train_mode == "classifier_only" else "SciBERT full fine-tune" if "scibert" in config["model_name"].lower() else "RuBERT full fine-tune"),
        "split": "test",
        "record_count": len(test_records),
        "best_epoch": best_epoch,
        "best_validation_micro_f1": best_f1,
        "history": history,
        "config": config,
        "environment": {
            "python": platform.python_version(),
            "os": platform.platform(),
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "numpy": np.__version__,
            "device": str(device),
            "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
            "trainable_parameters": sum(p.numel() for _, p in trainable),
            "elapsed_seconds": elapsed,
        },
    })
    return test_result, best_state


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/scibert.json")
    parser.add_argument("--data", default="data/synthetic_records.jsonl")
    parser.add_argument("--output", default="reports/scibert-test.json")
    parser.add_argument("--checkpoint", default="runs/scibert/full-25ep.pt")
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
