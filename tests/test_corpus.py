import sys
import unittest
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from lab04 import ENTITY_TYPES
from lab04.build_data import generate
from lab04.schema import bio_labels, decode_bio, validate_spans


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
            self.assertEqual(len(record["tokens"]), len(record["bio_labels"]))
            self.assertEqual(bio_labels(record["tokens"], record["entities"]),
                             record["bio_labels"])
            self.assertEqual(decode_bio(text, record["tokens"], record["bio_labels"]),
                             record["entities"])

    def test_deterministic_seed(self):
        self.assertEqual(generate(2026), generate(2026))
        self.assertNotEqual(generate(2026), generate(2027))


if __name__ == "__main__":
    unittest.main()
