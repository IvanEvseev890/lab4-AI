"""Character spans and word-level BIO labels with exact source offsets."""

import re

from . import ENTITY_TYPES

TOKEN_RE = re.compile(r"\w+|[^\w\s]", re.UNICODE)


def tokenize(text):
    return [
        {"text": match.group(), "start": match.start(), "end": match.end()}
        for match in TOKEN_RE.finditer(text)
    ]


def validate_spans(text, spans):
    previous_end = 0
    for span in sorted(spans, key=lambda item: (item["start"], item["end"])):
        start, end = span["start"], span["end"]
        if not (0 <= start < end <= len(text)):
            raise ValueError(f"Invalid character range: {span}")
        if start < previous_end:
            raise ValueError(f"Overlapping character ranges: {span}")
        if span["type"] not in ENTITY_TYPES:
            raise ValueError(f"Unknown entity type: {span['type']}")
        if text[start:end] != span["text"]:
            raise ValueError(f"Span does not match source text: {span}")
        previous_end = end


def bio_labels(tokens, spans):
    labels = ["O"] * len(tokens)
    for span in spans:
        covered = [i for i, token in enumerate(tokens)
                   if token["start"] < span["end"] and token["end"] > span["start"]]
        if not covered or tokens[covered[0]]["start"] != span["start"] or tokens[covered[-1]]["end"] != span["end"]:
            raise ValueError(f"Entity is not aligned with token boundaries: {span}")
        for position, index in enumerate(covered):
            token = tokens[index]
            if token["start"] < span["start"] or token["end"] > span["end"]:
                raise ValueError(f"Token crosses entity boundary: {span}")
            labels[index] = ("B-" if position == 0 else "I-") + span["type"]
    return labels


def decode_bio(text, tokens, labels):
    if len(tokens) != len(labels):
        raise ValueError("Token and label counts differ")
    result = []
    active = None
    for token, label in zip(tokens, labels):
        if label == "O":
            if active:
                result.append(active)
                active = None
            continue
        prefix, kind = label.split("-", 1)
        if prefix not in ("B", "I") or kind not in ENTITY_TYPES:
            raise ValueError(f"Invalid BIO label: {label}")
        if prefix == "B" or not active or active["type"] != kind:
            if active:
                result.append(active)
            active = {"start": token["start"], "end": token["end"], "type": kind}
        else:
            active["end"] = token["end"]
    if active:
        result.append(active)
    for span in result:
        span["text"] = text[span["start"]:span["end"]]
    return result
