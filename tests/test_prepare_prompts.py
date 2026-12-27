"""Unit tests for prompt preparation and compression methods."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent.parent / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from prepare_prompts import (
    CleanupLevel,
    bm25_rows,
    build_dictionary_prompt,
    build_prompt,
    clean_prompt,
    compress_dictionary_question,
    lemmas,
    normalize_whitespace,
    select_context,
    select_context_token_aware,
    select_sentences,
    terms,
    variants,
)


class DictionaryInstructionTests(unittest.TestCase):
    def test_legend_keeps_the_brevity_instruction(self):
        for language, word in (("uk", "коротко"), ("en", "briefly")):
            record = {"id": "x", "context": "C.", "question": "Q?", "answers": ["C"],
                      "language": language}
            self.assertIn(word, build_dictionary_prompt(record, "squad"))


class PreparePromptsTests(unittest.TestCase):
    def test_clean_prompt_strips_outer_courtesy_only(self) -> None:
        record = {
            "id": "q1",
            "context": "Привіт у контексті. Дякую залишається тут.",
            "question": "Яка відповідь?",
            "answers": ["так"],
            "is_unanswerable": False,
        }
        original = build_prompt(record, "squad")
        cleaned = clean_prompt(original)
        self.assertNotIn("Привіт! Будь ласка", cleaned)
        self.assertNotIn("Дякую наперед!", cleaned)
        self.assertIn("Привіт у контексті. Дякую залишається тут.", cleaned)
        self.assertIn("Запитання: Яка відповідь?\nВідповідь:", cleaned)

    def test_normalize_whitespace_collapses_newlines_and_spaces(self) -> None:
        self.assertEqual(normalize_whitespace("  a\n\tb   c  "), "a b c")

    def test_bm25_select_context_respects_budget_and_retains_answer_sentence(self) -> None:
        context = (
            "Cats are small domesticated mammals. "
            "The Eiffel Tower is located in Paris, France. "
            "Many tourists visit museums every year."
        )
        question = "Where is the Eiffel Tower located?"
        selected = select_context(context, question, budget=10)
        self.assertIn("Eiffel Tower", selected)
        self.assertLessEqual(len(selected.split()), 10)

    def test_dictionary_compression_tracks_used_codes_in_order(self) -> None:
        question = (
            "Поверни JSON з полями name і status. "
            "Не включай скасовані. Не вигадуй відсутню дату."
        )
        compressed, codes = compress_dictionary_question(question)
        self.assertEqual(codes, ["J", "NA", "EX"])
        self.assertIn("J", compressed)
        self.assertIn("NA", compressed)
        self.assertIn("EX", compressed)
        self.assertNotIn("Поверни JSON", compressed)

    def test_variants_outputs_expected_methods(self) -> None:
        squad_record = {
            "id": "s1",
            "context": "Sentence one. Sentence two.",
            "question": "Question?",
            "answers": ["one"],
            "is_unanswerable": False,
        }
        squad_methods = [row["method"] for row in variants(squad_record, "squad", 120)]
        self.assertEqual(
            squad_methods,
            ["baseline", "whitespace", "rule_cleanup", "bm25", "dictionary"],
        )

        ext_record = {
            "id": "e1",
            "task_type": "structured_extraction",
            "context": "Товар А — 10 грн.",
            "question": "Поверни JSON з ціною.",
            "expected": {"price": 10},
            "constraints": ["valid_json"],
        }
        ext_methods = [row["method"] for row in variants(ext_record, "extraction", 120)]
        self.assertEqual(
            ext_methods,
            ["baseline", "whitespace", "rule_cleanup", "dictionary"],
        )

    def test_clean_prompt_conservative_keeps_polite_request(self) -> None:
        record = {
            "id": "q1",
            "language": "uk",
            "context": "Context.",
            "question": "Question?",
            "answers": ["yes"],
            "is_unanswerable": False,
        }
        original = build_prompt(record, "squad")
        cleaned = clean_prompt(original, level=CleanupLevel.CONSERVATIVE)
        # Conservative removes greetings/thanks but keeps polite request
        self.assertNotIn("Привіт! Будь ласка", cleaned)
        self.assertNotIn("Дякую наперед!", cleaned)
        self.assertIn("Будь ласка, допоможи мені", cleaned)

    def test_clean_prompt_moderate_removes_polite_request(self) -> None:
        record = {
            "id": "q1",
            "language": "uk",
            "context": "Context.",
            "question": "Question?",
            "answers": ["yes"],
            "is_unanswerable": False,
        }
        original = build_prompt(record, "squad")
        cleaned = clean_prompt(original, level=CleanupLevel.MODERATE)
        # Moderate removes greetings, thanks, AND polite request
        self.assertNotIn("Привіт! Будь ласка", cleaned)
        self.assertNotIn("Дякую наперед!", cleaned)
        self.assertNotIn("Будь ласка, допоможи мені", cleaned)

    def test_clean_prompt_aggressive_removes_hedging(self) -> None:
        # Use build_prompt to create proper structure, then add hedging in task
        record = {
            "id": "q1",
            "context": "Текст контексту.",
            "question": "Питання? Я думаю, це важливо.",
            "answers": ["так"],
            "is_unanswerable": False,
        }
        original = build_prompt(record, "squad")
        # Original: "Привіт! Будь ласка, допоможи мені, якщо можеш. Відповідай коротко, використовуючи лише контекст. Якщо відповіді немає, напиши UNKNOWN. Контекст: Текст контексту.\nЗапитання: Питання? Я думаю, це важливо.\nВідповідь:"
        cleaned = clean_prompt(original, level=CleanupLevel.AGGRESSIVE)
        # Aggressive should remove "Я думаю" from the task portion
        self.assertNotIn("Я думаю", cleaned)
        self.assertNotIn("можливо", cleaned.lower())

    def test_select_context_token_aware_respects_token_budget(self) -> None:
        # Simple mock tokenizer that splits by whitespace
        class MockTokenizer:
            def encode(self, text: str) -> list[int]:
                return list(range(len(text.split())))

        context = "Sentence one. Sentence two. Sentence three."
        question = "Which sentence?"
        tokenizer = MockTokenizer()
        selected = select_context_token_aware(context, question, budget_tokens=2, tokenizer=tokenizer)
        # Should fit within 2 tokens (approx 2 words)
        self.assertLessEqual(len(tokenizer.encode(selected)), 2)

    def test_variants_accepts_cleanup_level(self) -> None:
        squad_record = {
            "id": "s1",
            "language": "uk",
            "context": "Context.",
            "question": "Question?",
            "answers": ["yes"],
            "is_unanswerable": False,
        }
        # Should not raise
        rows = variants(squad_record, "squad", 120, cleanup_level=CleanupLevel.AGGRESSIVE)
        rule_cleanup_row = next(r for r in rows if r["method"] == "rule_cleanup")
        self.assertNotIn("Я думаю", rule_cleanup_row["prompt"])

    def test_wrapper_follows_record_language(self) -> None:
        record = {"id": "1", "context": "It is red.", "question": "What colour?"}
        prompt = build_prompt(record, "squad")
        self.assertIn("Context: It is red.\nQuestion: What colour?", prompt)
        cleaned = clean_prompt(prompt)
        self.assertTrue(cleaned.startswith("Answer briefly"))
        self.assertNotIn("Thanks", cleaned)

    def test_bm25_keeps_document_order_and_paragraphs(self) -> None:
        context = "Cats sleep. Dogs bark.\nBirds fly far. Dogs and cats bark together."
        selected = select_context(context, "Do dogs bark together?", 7)
        self.assertEqual(selected, "Dogs bark.\nDogs and cats bark together.")

    def test_lemmas_match_inflected_words(self) -> None:
        context = "Зустрічі були щотижня. Керівницею проєкту стала Олена."

        def select(split) -> str:
            return select_sentences(
                context, "Хто вів проєкт?", 5, lambda text: len(text.split()), split
            )

        self.assertEqual(lemmas("Проєкту, проєктами"), ["проєкт", "проєкт"])
        self.assertIn("Зустрічі", select(terms))
        self.assertIn("Олена", select(lemmas))

    def test_bm25_does_not_split_after_abbreviations(self) -> None:
        context = "Бюджет — 571 тис. грн. Команда проводить нараду."
        self.assertEqual(select_context(context, "Який бюджет?", 5), "Бюджет — 571 тис. грн.")

    def test_percentage_budgets_are_respected_for_both_tasks(self) -> None:
        class MockTokenizer:
            def encode(self, text: str) -> list[str]:
                return text.split()

        context = " ".join(f"Fact {i} about topic {i}." for i in range(20))
        record = {"id": "1", "context": context, "question": "What about topic 7?"}
        for task_type in ("squad", "extraction"):
            rows = bm25_rows(record, task_type, [75, 50, 25], MockTokenizer())
            self.assertEqual([r["method"] for r in rows], ["bm25_75", "bm25_50", "bm25_25"])
            for row, percent in zip(rows, (75, 50, 25), strict=True):
                self.assertLessEqual(row["compressed_context_tokens"], percent)
                self.assertIn("Fact 7", row["prompt"])

    def test_dictionary_without_codes_keeps_instruction(self) -> None:
        record = {"id": "1", "context": "A.", "question": "Give the name.", "language": "en"}
        prompt = build_dictionary_prompt(record, "extraction")
        self.assertNotIn("Legend", prompt)
        self.assertIn("return only valid JSON", prompt)

    def test_natural_prompt_is_used_verbatim(self) -> None:
        record = {"id": "1", "context": "Факт.", "question": "Що?", "prompt": "Слухай, ось: Факт. Що?"}
        self.assertEqual(build_prompt(record, "squad"), record["prompt"])
        self.assertEqual(build_prompt(record, "squad", context="Ф."), "Слухай, ось: Ф. Що?")


if __name__ == "__main__":
    unittest.main()
