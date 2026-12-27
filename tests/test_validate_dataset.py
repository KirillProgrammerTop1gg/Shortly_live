"""Unit tests for dataset validation."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent.parent / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from validate_dataset import validate_extraction, validate_squad


class ValidateDatasetTests(unittest.TestCase):
    def test_validate_squad_rejects_conflicting_unanswerable_flag(self) -> None:
        bad = [
            {
                "id": "s1",
                "context": "Hello world.",
                "question": "What?",
                "answers": [],
                "is_unanswerable": False,
            }
        ]
        with self.assertRaises(ValueError):
            validate_squad(bad, Path("dummy.jsonl"))

    def test_validate_squad_checks_the_quotation(self) -> None:
        record = {
            "id": "s1", "context": "Навчався у Франції.", "question": "Де?",
            "answers": ["Франція"], "is_unanswerable": False, "evidence": "у Франції",
        }
        validate_squad([record], Path("dummy.jsonl"))
        for evidence in ("у Польщі", ""):
            with self.subTest(evidence), self.assertRaises(ValueError):
                validate_squad([{**record, "evidence": evidence}], Path("dummy.jsonl"))

    def test_validate_extraction_accepts_valid_record(self) -> None:
        good = [
            {
                "id": "e1",
                "task_type": "structured_extraction",
                "context": "Товар 1 — 10 грн.",
                "question": "Поверни JSON.",
                "expected": {"price": 10},
                "constraints": ["valid_json"],
            }
        ]
        validate_extraction(good, Path("dummy.jsonl"))


    def test_natural_prompt_must_contain_context(self) -> None:
        record = {"id": "1", "context": "Факт", "question": "?", "answers": ["Факт"],
                  "is_unanswerable": False, "prompt": "Ось: Факт. Що?"}
        validate_squad([record], Path("x"))
        with self.assertRaises(ValueError):
            validate_squad([{**record, "prompt": "Інше"}], Path("x"))


if __name__ == "__main__":
    unittest.main()
