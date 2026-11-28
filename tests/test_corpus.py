import re
import sys
import unittest
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from lab04 import ENTITY_TYPES
from lab04.build_data import generate
from lab04.schema import bio_labels, decode_bio, tokenize, validate_spans


class CorpusTests(unittest.TestCase):
    def test_size_classes_and_group_isolation(self):
        records = generate()
        self.assertEqual(len(records), 160)
        self.assertEqual(sum(not record["entities"] for record in records), 32)
        counts = Counter(span["type"] for record in records for span in record["entities"])
        self.assertTrue(all(counts[kind] >= 25 for kind in ENTITY_TYPES))
        self.assertEqual(len({record["text"] for record in records}), 160)
        names = [span["text"] for record in records for span in record["entities"] if span["type"] == "ИМЯ"]
        self.assertEqual(len(set(names)), 32)
        splits = {}
        for record in records:
            splits.setdefault(record["group_id"], record["split"])
            self.assertEqual(splits[record["group_id"]], record["split"])

    def test_offsets_and_bio_roundtrip(self):
        for record in generate():
            text = record["text"]
            validate_spans(text, record["entities"])
            for span in record["entities"]:
                self.assertEqual(text[span["start"]:span["end"]], span["text"])
            self.assertEqual(len(record["tokens"]), len(record["bio_labels"]))
            self.assertEqual(bio_labels(record["tokens"], record["entities"]),
                             record["bio_labels"])
            self.assertEqual(decode_bio(text, record["tokens"], record["bio_labels"]),
                             record["entities"])

    def test_templates_and_hard_cases(self):
        records = generate()
        by_split = {part: [r for r in records if r["split"] == part]
                    for part in ("train", "val", "test")}
        template_ids = {part: {r["template_id"] for r in items}
                        for part, items in by_split.items()}

        def skeleton(record):
            text = record["text"]
            for span in reversed(record["entities"]):
                text = text[:span["start"]] + "<" + span["type"] + ">" + text[span["end"]:]
            return re.sub(r"\d+", "0", text)

        skeletons = {part: {skeleton(r) for r in items}
                     for part, items in by_split.items()}
        for left, right in (("train", "val"), ("train", "test"), ("val", "test")):
            self.assertTrue(template_ids[left].isdisjoint(template_ids[right]))
            self.assertTrue(skeletons[left].isdisjoint(skeletons[right]))
        names = [span["text"] for record in records for span in record["entities"]
                 if span["type"] == "ИМЯ"]
        self.assertTrue(any("\n" in name for name in names))
        self.assertTrue(any("-" in name for name in names))
        self.assertTrue(any("П. А." in name for name in names))
        self.assertTrue(any("87" in r["text"] for r in records if not r["entities"]))

    def test_rejects_overlapping_ranges(self):
        text = "Иванов Иван"
        spans = [
            {"start": 0, "end": 6, "type": "ИМЯ", "text": "Иванов"},
            {"start": 4, "end": 11, "type": "ИМЯ", "text": "ов Иван"},
        ]
        with self.assertRaises(ValueError):
            validate_spans(text, spans)

    def test_rejects_out_of_bounds_and_mismatched_spans(self):
        text = "Иванов Иван"
        invalid = [
            {"start": -1, "end": 3, "type": "ИМЯ", "text": ""},
            {"start": 0, "end": len(text) + 1, "type": "ИМЯ", "text": text},
            {"start": 4, "end": 4, "type": "ИМЯ", "text": ""},
            {"start": 0, "end": 6, "type": "ИМЯ", "text": "Петров"},
        ]
        for span in invalid:
            with self.subTest(span=span), self.assertRaises(ValueError):
                validate_spans(text, [span])

    def test_rejects_wrong_bio_label_count(self):
        text = "Иванов Иван"
        tokens = tokenize(text)
        with self.assertRaises(ValueError):
            decode_bio(text, tokens, ["O"] * (len(tokens) - 1))

    def test_deterministic_seed(self):
        self.assertEqual(generate(2026), generate(2026))
        self.assertNotEqual(generate(2026), generate(2027))


if __name__ == "__main__":
    unittest.main()
