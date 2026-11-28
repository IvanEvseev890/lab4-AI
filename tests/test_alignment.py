import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from lab04 import LABELS
from lab04.alignment import align_labels, first_subtoken_positions


class AlignmentTests(unittest.TestCase):
    def test_special_padding_and_subsequent_subtokens_are_ignored(self):
        word_labels = ["B-ИМЯ", "I-ИМЯ", "O"]
        word_ids = [None, 0, 0, 1, 2, None, None]
        label2id = {label: index for index, label in enumerate(LABELS)}
        self.assertEqual(
            align_labels(word_labels, word_ids, label2id),
            [-100, label2id["B-ИМЯ"], -100, label2id["I-ИМЯ"],
             label2id["O"], -100, -100],
        )
        self.assertEqual(first_subtoken_positions(word_ids), [1, 3, 4])


if __name__ == "__main__":
    unittest.main()
