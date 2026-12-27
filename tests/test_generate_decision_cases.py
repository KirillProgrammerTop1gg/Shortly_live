"""Tests for the rule decision dataset."""

import re
import sys
import unittest
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from generate_decision_cases import EXCHANGE, REFUND, REJECT, decide, generate, plural_form
from score_predictions import decision_scores
from validate_dataset import validate_extraction

GOOD = {"days": 5, "receipt": True, "used": False, "defect": False}


def solve_from_text(record):
    """Recover the decision from English text independently of the generator's facts."""
    context = record["context"]
    window = int(re.search(r"If more than (\d+) days have passed", context).group(1))
    number = re.search(r"request (\d+)", record["question"]).group(1)
    request = next(line for line in context.splitlines()
                   if line.startswith(f"Request {number}:"))
    if int(re.search(r"(\d+) days ago", request).group(1)) > window:
        return REJECT
    if "already been used" in request and "is defective" not in request:
        return REJECT
    return REFUND if "there is a receipt" in request else EXCHANGE


class DecisionCasesTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.records = generate(42)

    def test_rules(self):
        cases = [
            ({}, REFUND), ({"days": 14}, REFUND), ({"days": 15}, REJECT),
            ({"receipt": False}, EXCHANGE), ({"used": True}, REJECT),
            ({"used": True, "defect": True}, REFUND),
            ({"used": True, "defect": True, "receipt": False}, EXCHANGE),
            ({"used": True, "defect": True, "days": 15}, REJECT),
        ]
        for change, expected in cases:
            with self.subTest(change):
                self.assertEqual(decide({**GOOD, **change}, 14), expected)

    def test_valid_reproducible_and_balanced(self):
        validate_extraction(self.records, Path("decision"))
        self.assertEqual(self.records, generate(42))
        test = [r for r in self.records if r["language"] == "uk" and r["split"] == "test"]
        labels = Counter(r["expected"]["decision"] for r in test)
        self.assertEqual(len(test), 105)
        self.assertLessEqual(max(labels.values()) / len(test), 0.41)

    def test_expected_decision_follows_from_the_text(self):
        for record in self.records:
            if record["language"] == "en":
                self.assertEqual(solve_from_text(record), record["expected"]["decision"],
                                 record["id"])
                self.assertEqual(record["expected"]["late"],
                                 record["expected"]["days"] > record["expected"]["limit"])

    def test_facts_are_scored_apart_from_the_decision(self):
        expected = {"days": 5, "used": True, "decision": 3}
        self.assertEqual(decision_scores({"days": 5, "used": False, "decision": "3"}, expected),
                         {"decision_correct": 1.0, "facts_correct": 0.5})
        self.assertEqual(decision_scores(None, expected),
                         {"decision_correct": 0.0, "facts_correct": 0.0})

    def test_ukrainian_plural_forms(self):
        self.assertEqual([plural_form(n) for n in (1, 2, 5, 11, 12, 21, 24, 111)],
                         [0, 1, 2, 2, 2, 0, 1, 2])

    def test_languages_state_the_same_numbers(self):
        for uk, en in zip(self.records[::2], self.records[1::2], strict=True):
            self.assertEqual(re.findall(r"\d+", uk["context"]), re.findall(r"\d+", en["context"]))
            self.assertEqual(uk["expected"], en["expected"])


if __name__ == "__main__":
    unittest.main()
