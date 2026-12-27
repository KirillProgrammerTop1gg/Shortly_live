"""Tests for the questions about texts first written in Ukrainian."""

import copy
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

from prepare_native_qa import build_record, control_prompt

CASE = {
    "id": "prose-99", "genre": "prose", "question": "Хто прийшов?", "answers": ["Іван"],
    "answers_en": ["Ivan"],
    "evidence": "прийшов Іван", "text": "Зранку прийшов Іван. Потім почався дощ, і всі пішли.",
    "source": {"author": "А", "title": "Т", "url": "u", "revision": "1", "licence": "CC"},
}


class NativeQaTest(unittest.TestCase):
    def test_record(self):
        record = build_record(CASE)
        self.assertEqual((record["position"], record["length_tier"], record["is_unanswerable"]),
                         ("start", "short", False))

    def test_wrong_cases_are_rejected(self):
        for change in ({"evidence": "прийшов Петро"}, {"answers": []}, {"answers_en": []}, {"evidence": ""},
                       {"question": " "}, {"source": {**CASE["source"], "licence": ""}}):
            with self.subTest(change), self.assertRaises(ValueError):
                build_record({**copy.deepcopy(CASE), **change})

    def test_control_has_no_text(self):
        row = {"id": "x", "method": "baseline", "prompt": "Зранку прийшов Іван",
               "prompt_token_count": 9, "tokenizer": "t"}
        control = control_prompt(row, "Хто прийшов?")
        self.assertEqual(control["method"], "no_context")
        self.assertNotIn("Іван", control["prompt"])
        self.assertNotIn("prompt_token_count", control)

    def test_dataset(self):
        cases = json.loads((ROOT / "data/native-qa/cases.json").read_text(encoding="utf-8"))
        records = [build_record(case) for case in cases]
        self.assertEqual(len({r["context"] for r in records}), 90)
        for genre in ("prose", "memoir", "modern"):
            self.assertEqual(sum(r["genre"] == genre for r in records), 30)


if __name__ == "__main__":
    unittest.main()
