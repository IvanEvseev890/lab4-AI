"""Mask validated character spans in synthetic examples."""

import argparse
import json
from pathlib import Path

from . import ENTITY_TYPES
from .build_data import load_corpus


def mask_text(text, spans):
    """Replace spans right to left; overlapping spans become one generic mask."""
    intervals = []
    for span in spans:
        start, end = span["start"], span["end"]
        if (not isinstance(start, int) or isinstance(start, bool)
                or not isinstance(end, int) or isinstance(end, bool)
                or not 0 <= start < end <= len(text)):
            raise ValueError(f"Invalid character range: {span}")
        if span["type"] not in ENTITY_TYPES:
            raise ValueError(f"Unknown entity type: {span['type']}")
        if "text" in span and text[start:end] != span["text"]:
            raise ValueError(f"Span does not match source text: {span}")
        intervals.append((start, end, span["type"]))

    intervals.sort(key=lambda item: (item[0], item[1]))
    merged = []
    for start, end, kind in intervals:
        if merged and start < merged[-1]["end"]:
            merged[-1]["end"] = max(merged[-1]["end"], end)
            merged[-1]["overlap"] = True
        else:
            merged.append({"start": start, "end": end,
                           "type": kind, "overlap": False})

    masked = text
    for interval in reversed(merged):
        marker = "[СКРЫТО]" if interval["overlap"] else f"[{interval['type']}]"
        masked = (masked[:interval["start"]] + marker
                  + masked[interval["end"]:])
    return masked


def main():
    parser = argparse.ArgumentParser(
        description="Save before/after examples from the generated synthetic corpus"
    )
    parser.add_argument("--data", default="data/synthetic_records.jsonl")
    parser.add_argument("--output", default="reports/masking-examples.json")
    parser.add_argument("--count", type=int, default=8)
    args = parser.parse_args()
    if args.count < 1:
        raise ValueError("Count must be positive")
    records = load_corpus(args.data)
    examples = []
    for record in records:
        if record["split"] != "test" or not record["entities"]:
            continue
        if not record["id"].startswith("SYN-"):
            raise ValueError("Only generated synthetic records are allowed")
        before = record["text"]
        after = mask_text(before, record["entities"])
        if after == before:
            raise ValueError(f"No masks applied to {record['id']}")
        examples.append({
            "record_id": record["id"],
            "before": before,
            "after": after,
            "entity_types": [span["type"] for span in record["entities"]],
        })
        if len(examples) == args.count:
            break
    if len(examples) < args.count:
        raise ValueError("Not enough synthetic test examples")
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(examples, ensure_ascii=False, indent=2) + "\n",
                      encoding="utf-8")
    print(f"Saved {len(examples)} synthetic masking examples to {output}")


if __name__ == "__main__":
    main()