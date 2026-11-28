"""Reproduce subtoken and context-window diagnostics on synthetic text."""

import argparse
import json
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
os.environ.setdefault("HF_HOME", str(PROJECT_ROOT / ".cache" / "huggingface"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")

from transformers import AutoTokenizer

from .build_data import load_corpus
from .schema import tokenize
from .scibert import prepare


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/synthetic_records.jsonl")
    parser.add_argument("--output", default="reports/diagnostics.json")
    args = parser.parse_args()

    records = load_corpus(args.data)
    negative = next(record for record in records
                    if record["split"] == "test" and not record["entities"])
    long_text = (negative["text"] + " ") * 10
    words = tokenize(long_text)
    long_record = {
        "id": "PROBE-LONG",
        "text": long_text,
        "tokens": words,
        "bio_labels": ["O"] * len(words),
    }
    result = {
        "source": "ten repetitions of one synthetic negative test record",
        "long_word_tokens": len(words),
        "rare_word": "Петрозаводск",
        "models": {},
    }
    for name in ("scibert", "rubert"):
        config = json.loads(Path(f"configs/{name}.json").read_text(encoding="utf-8"))
        tokenizer = AutoTokenizer.from_pretrained(
            config["model_name"], revision=config["revision"],
            use_fast=True, local_files_only=True,
        )
        pieces = tokenizer(result["rare_word"], add_special_tokens=False).tokens()
        encoded = tokenizer([word["text"] for word in words],
                            is_split_into_words=True, truncation=False)
        try:
            prepare([long_record], tokenizer, config["max_length"])
        except ValueError as error:
            rejection = str(error)
        else:
            raise AssertionError("Long synthetic record was silently truncated")
        result["models"][name] = {
            "model_name": config["model_name"],
            "revision": config["revision"],
            "rare_word_subtokens": pieces,
            "rare_word_subtoken_count": len(pieces),
            "long_subtoken_count_with_special_tokens": len(encoded["input_ids"]),
            "max_length": config["max_length"],
            "long_record_rejection": rejection,
        }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n",
                      encoding="utf-8")
    print(json.dumps({
        "long_word_tokens": result["long_word_tokens"],
        "rare_word_counts": {name: details["rare_word_subtoken_count"]
                             for name, details in result["models"].items()},
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()