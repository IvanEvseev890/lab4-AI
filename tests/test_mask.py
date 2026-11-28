import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from lab04.build_data import generate
from lab04.mask import mask_text


class MaskTests(unittest.TestCase):
    def test_right_to_left_keeps_unmasked_text(self):
        text = "Полис ТЕСТ-0042; контакт student042@example.org."
        spans = [
            self.span(text, "ТЕСТ-0042", "ИДЕНТИФИКАТОР"),
            self.span(text, "student042@example.org", "ПОЧТА"),
        ]
        self.assertEqual(
            mask_text(text, spans),
            "Полис [ИДЕНТИФИКАТОР]; контакт [ПОЧТА].",
        )
        self.assertEqual(mask_text(text, list(reversed(spans))),
                         "Полис [ИДЕНТИФИКАТОР]; контакт [ПОЧТА].")

    def test_overlap_is_merged_and_hides_union(self):
        text = "abc ТЕСТ-0042 xyz"
        spans = [
            {"start": 4, "end": 13, "type": "ИДЕНТИФИКАТОР"},
            {"start": 8, "end": 15, "type": "ИМЯ"},
        ]
        self.assertEqual(mask_text(text, spans), "abc [СКРЫТО]yz")
        self.assertEqual(mask_text(text, list(reversed(spans))), "abc [СКРЫТО]yz")

    def test_adjacent_ranges_remain_separate(self):
        text = "АннаИван"
        spans = [
            {"start": 0, "end": 4, "type": "ИМЯ"},
            {"start": 4, "end": 8, "type": "ИМЯ"},
        ]
        self.assertEqual(mask_text(text, spans), "[ИМЯ][ИМЯ]")

    def test_rejects_bad_offsets_and_mismatched_source(self):
        text = "Полис ТЕСТ-0042"
        invalid = [
            {"start": -1, "end": 3, "type": "ИМЯ"},
            {"start": 0, "end": len(text) + 1, "type": "ИМЯ"},
            {"start": 4, "end": 4, "type": "ИМЯ"},
            {"start": 0, "end": 5, "type": "НЕИЗВЕСТНО"},
            {"start": 6, "end": len(text), "type": "ИДЕНТИФИКАТОР",
             "text": "ТЕСТ-9999"},
        ]
        for span in invalid:
            with self.subTest(span=span), self.assertRaises(ValueError):
                mask_text(text, [span])

    def test_no_spans_and_line_break(self):
        self.assertEqual(mask_text("Без сущностей.", []), "Без сущностей.")
        text = "Пациент Анны-\nМарии."
        self.assertEqual(mask_text(
            text, [self.span(text, "Анны-\nМарии", "ИМЯ")]
        ), "Пациент [ИМЯ].")

    def test_generated_identifier_is_removed_and_other_text_kept(self):
        record = next(
            record for record in generate()
            if record["split"] == "test"
            and any(span["type"] == "ИДЕНТИФИКАТОР"
                    for span in record["entities"])
        )
        text = record["text"]
        identifier = next(span for span in record["entities"]
                          if span["type"] == "ИДЕНТИФИКАТОР")
        masked = mask_text(text, [identifier])
        expected = (text[:identifier["start"]] + "[ИДЕНТИФИКАТОР]"
                    + text[identifier["end"]:])
        self.assertEqual(masked, expected)
        self.assertNotIn(identifier["text"], masked)
        place = next(span for span in record["entities"]
                     if span["type"] == "МЕСТО")
        self.assertIn(place["text"], masked)

    @staticmethod
    def span(text, value, kind):
        start = text.index(value)
        return {"start": start, "end": start + len(value),
                "type": kind, "text": value}


if __name__ == "__main__":
    unittest.main()