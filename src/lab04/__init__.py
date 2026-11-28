"""Synthetic medical-text de-identification lab."""

ENTITY_TYPES = (
    "ИМЯ", "ДАТА", "ТЕЛЕФОН", "ПОЧТА", "ИДЕНТИФИКАТОР",
    "МЕСТО", "ОРГАНИЗАЦИЯ", "ВОЗРАСТ",
)

LABELS = ("O",) + tuple(
    label for kind in ENTITY_TYPES for label in (f"B-{kind}", f"I-{kind}")
)
