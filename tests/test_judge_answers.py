"""Tests for judging answers by meaning and for the corrected UA-SQuAD references."""

import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from judge_answers import (
    judge_all,
    judge_prompt,
    load_judgements,
    parse_verdict,
    pending_prompts,
    rule_verdict,
    verdict,
)
from score_predictions import canonical_answer, with_english_answers
from ua_squad_corrections import AMBIGUOUS, ANSWERABLE

KNOWN = {"id": "1-uk", "pair_id": "1", "language": "uk", "question": "Хто?",
         "answers": ["Велика Британія"]}
KNOWN_EN = {"id": "1-en", "pair_id": "1", "language": "en", "question": "Who?",
            "answers": ["The UK"]}
MISSING = {"id": "2-uk", "language": "uk", "question": "Хто?", "answers": []}


class JudgeTests(unittest.TestCase):
    def test_unknown_with_explanation_is_unknown(self):
        self.assertEqual(canonical_answer("UNKNOWN. The text does not say."), "UNKNOWN")
        self.assertEqual(canonical_answer("Невідомо"), "UNKNOWN")
        self.assertEqual(canonical_answer("Unknowns are solved"), "Unknowns are solved")

    def test_rules_decide_exact_and_unknown_answers(self):
        self.assertTrue(rule_verdict(KNOWN, "велика британія."))
        self.assertFalse(rule_verdict(KNOWN, "UNKNOWN"))
        self.assertTrue(rule_verdict(MISSING, "UNKNOWN, бо в тексті цього немає"))
        self.assertIsNone(rule_verdict(KNOWN, "Britain"))
        self.assertIsNone(rule_verdict(MISSING, "Париж"))

    def test_case_forms_are_correct_without_the_judge(self):
        for city, answer in (("Полтава", "у Полтаві."), ("Суми", "Сумах"), ("Луцьк", "Луцьку")):
            self.assertTrue(rule_verdict({**KNOWN, "answers": [city]}, answer))
        for city, answer in (("Суми", "Сума"), ("Полтава", "Одесі"), ("Львів", "не у Львові")):
            self.assertIsNone(rule_verdict({**KNOWN, "answers": [city]}, answer))

    def test_english_answer_to_ukrainian_question_is_accepted(self):
        records = with_english_answers([KNOWN, KNOWN_EN])
        self.assertTrue(rule_verdict(records["1-uk"], "The UK"))
        self.assertIsNone(rule_verdict(records["1-en"], "Велика Британія"))

    def test_equal_answers_are_judged_once_without_the_method(self):
        runs = [{"id": "1-uk", "method": m, "prediction": "Britain"} for m in ("bm25", "mt")]
        pending = pending_prompts({"1-uk": KNOWN}, runs, set())
        self.assertEqual(len(pending), 1)
        self.assertNotIn("bm25", json.dumps(list(pending.values())))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "judgements.jsonl"
            self.assertEqual(judge_all(pending, lambda _: "CORRECT.", path), 0)
            judgements = load_judgements(path)
            self.assertEqual(verdict(KNOWN, "Britain", judgements), 1.0)
            self.assertIsNone(verdict(KNOWN, "France", judgements))
            self.assertFalse(pending_prompts({"1-uk": KNOWN}, runs, set(judgements)))

    def test_verdict_is_read_with_an_explanation_around_it(self):
        self.assertIs(parse_verdict("INCORRECT\n\nThe answer is CORRECT only if"), False)
        self.assertIs(parse_verdict("Matches Reference 2.\nVERDICT: CORRECT."), True)
        self.assertIs(parse_verdict("None match.\n**VERDICT:** INCORRECT"), False)
        self.assertIsNone(parse_verdict("The answer is correct, but"))

    def test_prompt_states_when_there_is_no_answer(self):
        self.assertIn("does not contain an answer", judge_prompt(MISSING, "Париж"))
        self.assertIn("Велика Британія", judge_prompt(KNOWN, "Britain"))

    def test_corrected_references_occur_in_the_ukrainian_text(self):
        path = Path("data/processed/real-long-qa.jsonl")
        records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        corrected = [r for r in records if r.get("corrected")]
        self.assertEqual({r["question_id"] for r in corrected}, set(ANSWERABLE))
        for record in corrected:
            self.assertTrue(any(a in record["context"] for a in record["answers"]))
            self.assertTrue(any(
                a.casefold() in record["ideal_translation"]["context"].casefold()
                for a in record["answers_en"]
            ), record["id"])
        self.assertEqual({r["question_id"] for r in records if r.get("ambiguous")}, AMBIGUOUS)


if __name__ == "__main__":
    unittest.main()
