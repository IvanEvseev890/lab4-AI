"""Interpretable rules for three classes of synthetic identifiers."""

import re

from .schema import validate_spans

EMAIL_RE = re.compile(
    r"(?<![\w.])[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}(?!\w)"
)
PHONE_RE = re.compile(
    r"(?<!\w)\+7\s*\(\d{3}\)\s*\d{3}-\d{2}-\d{2}(?!\d)"
)
ID_RE = re.compile(
    r"(?i)\b(?:полис|номер)\s+(?P<value>ТЕСТ-\d{4})\b"
)


def predict(text):
    spans = []
    for kind, pattern in (("ПОЧТА", EMAIL_RE), ("ТЕЛЕФОН", PHONE_RE)):
        for match in pattern.finditer(text):
            spans.append({"start": match.start(), "end": match.end(),
                          "type": kind, "text": match.group()})
    for match in ID_RE.finditer(text):
        start, end = match.span("value")
        spans.append({"start": start, "end": end,
                      "type": "ИДЕНТИФИКАТОР", "text": text[start:end]})
    spans.sort(key=lambda span: (span["start"], span["end"]))
    validate_spans(text, spans)
    return spans
