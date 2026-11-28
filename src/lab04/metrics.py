"""Strict entity metrics from type and character offsets."""

import random
from collections import Counter, defaultdict

from . import ENTITY_TYPES


def _key(span):
    return span["start"], span["end"], span["type"]


def _prf(counts):
    tp, fp, fn = (counts[name] for name in ("tp", "fp", "fn"))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"tp": tp, "fp": fp, "fn": fn,
            "precision": precision, "recall": recall, "f1": f1}


def score(gold_by_id, predicted_by_id):
    if set(gold_by_id) != set(predicted_by_id):
        raise ValueError("Gold and prediction record IDs differ")
    counts = {kind: Counter() for kind in ENTITY_TYPES}
    errors = []
    for record_id, gold in gold_by_id.items():
        predicted = predicted_by_id[record_id]
        gold_keys = {_key(span) for span in gold}
        pred_keys = {_key(span) for span in predicted}
        for kind in ENTITY_TYPES:
            actual = {item for item in gold_keys if item[2] == kind}
            found = {item for item in pred_keys if item[2] == kind}
            counts[kind]["tp"] += len(actual & found)
            counts[kind]["fp"] += len(found - actual)
            counts[kind]["fn"] += len(actual - found)
        unmatched_gold = [span for span in gold if _key(span) not in pred_keys]
        unmatched_pred = [span for span in predicted if _key(span) not in gold_keys]
        while unmatched_gold and unmatched_pred:
            candidates = [
                (min(g["end"], p["end"]) - max(g["start"], p["start"]), gi, pi)
                for gi, g in enumerate(unmatched_gold)
                for pi, p in enumerate(unmatched_pred)
            ]
            overlap, gi, pi = max(candidates)
            if overlap <= 0:
                break
            g, p = unmatched_gold.pop(gi), unmatched_pred.pop(pi)
            errors.append({
                "record_id": record_id,
                "reason": "wrong_type" if g["type"] != p["type"] else "boundary",
                "gold": g, "predicted": p,
            })
        for span in unmatched_gold:
            errors.append({"record_id": record_id, "reason": "missed", "gold": span})
        for span in unmatched_pred:
            errors.append({"record_id": record_id, "reason": "extra", "predicted": span})
    per_class = {kind: _prf(counts[kind]) for kind in ENTITY_TYPES}
    total = Counter()
    for class_counts in counts.values():
        total.update(class_counts)
    macro = {
        metric: sum(per_class[kind][metric] for kind in ENTITY_TYPES) / len(ENTITY_TYPES)
        for metric in ("precision", "recall", "f1")
    }
    confusion = Counter(
        (error["gold"]["type"], error["predicted"]["type"])
        for error in errors if error["reason"] == "wrong_type"
    )
    return {
        "per_class": per_class,
        "micro": _prf(total),
        "macro": macro,
        "type_confusion": [
            {"gold": gold, "predicted": pred, "count": count}
            for (gold, pred), count in sorted(confusion.items())
        ],
        "boundary_errors": sum(error["reason"] == "boundary" for error in errors),
        "errors": errors,
    }


def grouped_bootstrap(records, predicted_by_id, repeats=400, seed=2026):
    groups = defaultdict(list)
    for record in records:
        groups[record["group_id"]].append(record)
    group_ids = sorted(groups)
    if not group_ids:
        raise ValueError("Cannot bootstrap an empty dataset")
    rng = random.Random(seed)
    values = []
    for _ in range(repeats):
        gold, pred = {}, {}
        for sample_index in range(len(group_ids)):
            group_id = rng.choice(group_ids)
            for record in groups[group_id]:
                copy_id = f"{sample_index}:{record['id']}"
                gold[copy_id] = record["entities"]
                pred[copy_id] = predicted_by_id[record["id"]]
        values.append(score(gold, pred)["micro"]["f1"])
    values.sort()
    return {
        "method": "group bootstrap with replacement",
        "seed": seed, "repeats": repeats, "confidence": 0.95,
        "lower": values[int(0.025 * (repeats - 1))],
        "upper": values[int(0.975 * (repeats - 1))],
    }
