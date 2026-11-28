import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from lab04.build_data import generate
from lab04.metrics import grouped_bootstrap, score
from lab04.rules import predict


class RulesAndMetricsTests(unittest.TestCase):
    def test_rules_find_three_types_at_exact_offsets(self):
        text = "Полис ТЕСТ-0042; звонок +7 (000) 000-04-02, почта student@example.org."
        spans = predict(text)
        self.assertEqual(
            {span["type"] for span in spans},
            {"ИДЕНТИФИКАТОР", "ТЕЛЕФОН", "ПОЧТА"},
        )
        self.assertTrue(all(text[s["start"]:s["end"]] == s["text"] for s in spans))
        self.assertEqual(predict("Показатель ТЕСТ-0000 относится к прибору."), [])

    def test_strict_tp_fp_fn_and_boundary(self):
        gold = {
            "a": [{"start": 0, "end": 4, "type": "ИМЯ"}],
            "b": [{"start": 1, "end": 5, "type": "ДАТА"}],
        }
        pred = {
            "a": [{"start": 0, "end": 4, "type": "ИМЯ"},
                  {"start": 7, "end": 9, "type": "ПОЧТА"}],
            "b": [{"start": 1, "end": 4, "type": "ДАТА"}],
        }
        result = score(gold, pred)
        self.assertEqual(
            tuple(result["micro"][key] for key in ("tp", "fp", "fn")),
            (1, 2, 1),
        )
        self.assertEqual(result["boundary_errors"], 1)
        self.assertAlmostEqual(result["micro"]["precision"], 1 / 3)
        self.assertAlmostEqual(result["micro"]["recall"], 1 / 2)

    def test_type_confusion(self):
        gold = {"a": [{"start": 0, "end": 4, "type": "ИМЯ"}]}
        pred = {"a": [{"start": 0, "end": 4, "type": "ДАТА"}]}
        result = score(gold, pred)
        self.assertEqual(result["micro"]["tp"], 0)
        self.assertEqual(result["micro"]["fp"], 1)
        self.assertEqual(result["micro"]["fn"], 1)
        self.assertEqual(result["type_confusion"], [
            {"gold": "ИМЯ", "predicted": "ДАТА", "count": 1}
        ])
    def test_group_bootstrap_deterministic(self):
        records = [record for record in generate() if record["split"] == "test"]
        pred = {record["id"]: predict(record["text"]) for record in records}
        self.assertEqual(
            grouped_bootstrap(records, pred, repeats=30),
            grouped_bootstrap(records, pred, repeats=30),
        )


if __name__ == "__main__":
    unittest.main()
