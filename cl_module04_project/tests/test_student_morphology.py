import csv
import unittest
from pathlib import Path
from collections import Counter

ROOT = Path(__file__).resolve().parents[1]


def read_csv(relative):
    with (ROOT / relative).open(
        encoding="utf-8", newline=""
    ) as f:
        return list(csv.DictReader(f))


class StudentMorphologyTests(unittest.TestCase):

    def test_raw_case_count(self):
        rows = read_csv("data/raw/morph_cases.csv")
        self.assertEqual(len(rows), 36)

    def test_unique_case_ids(self):
        rows = read_csv("data/raw/morph_cases.csv")
        ids = [r["case_id"] for r in rows]
        self.assertEqual(len(ids), len(set(ids)))

    def test_gold_preserves_source(self):
        raw = read_csv("data/raw/morph_cases.csv")
        gold = read_csv("data/student/gold_morphology.csv")
        fields = ["case_id", "sentence", "target", "case_type"]
        self.assertEqual(
            [[r[k] for k in fields] for r in raw],
            [[r[k] for k in fields] for r in gold]
        )

    def test_gold_statuses(self):
        rows = read_csv("data/student/gold_morphology.csv")
        statuses = Counter(r["gold_status"] for r in rows)
        self.assertGreaterEqual(statuses["FIXED"], 30)
        self.assertEqual(
            statuses["FIXED"] + statuses["NEEDS_REVIEW"], 36
        )

    def test_three_tools_per_case(self):
        rows = read_csv("outputs/tool_predictions.csv")
        counts = Counter(r["case_id"] for r in rows)
        self.assertEqual(len(counts), 36)
        self.assertTrue(all(n == 3 for n in counts.values()))
        self.assertEqual(
            {r["tool"] for r in rows},
            {"pymorphy3", "spacy", "mystem"}
        )

    def test_no_tool_failures(self):
        rows = read_csv("outputs/tool_predictions.csv")
        self.assertEqual(len(rows), 108)
        self.assertTrue(
            all(not r["tool_error"].strip() for r in rows)
        )

    def test_error_analysis_matches_results(self):
        errors = read_csv("data/student/error_analysis.csv")
        details = read_csv("outputs/evaluation_details.csv")
        actual = {
            (r["case_id"], r["tool"])
            for r in details
            if r["joint_ok"] == "False"
        }
        selected = {
            (r["case_id"], r["tool"]) for r in errors
        }
        self.assertGreaterEqual(len(selected), 12)
        self.assertTrue(selected <= actual)


if __name__ == "__main__":
    unittest.main()
