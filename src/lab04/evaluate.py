"""Evaluate regular-expression baseline on the held-out test records."""

import argparse
import hashlib
import json
from pathlib import Path

from .build_data import load_corpus
from .metrics import grouped_bootstrap, score
from .rules import predict


def evaluate_rules(records, data_sha256):
    test_records = [record for record in records if record["split"] == "test"]
    predictions = {
        record["id"]: predict(record["text"]) for record in test_records
    }
    result = score(
        {record["id"]: record["entities"] for record in test_records},
        predictions,
    )
    result.update({
        "system": "regex", "split": "test", "record_count": len(test_records),
        "data_sha256": data_sha256,
        "bootstrap_micro_f1": grouped_bootstrap(test_records, predictions),
    })
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/synthetic_records.jsonl")
    parser.add_argument("--output", default="reports/regex-test.json")
    args = parser.parse_args()
    data_path = Path(args.data)
    records = load_corpus(data_path)
    result = evaluate_rules(
        records, hashlib.sha256(data_path.read_bytes()).hexdigest()
    )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({
        "system": result["system"], "split": result["split"],
        "micro": result["micro"], "macro": result["macro"],
        "bootstrap_micro_f1": result["bootstrap_micro_f1"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
