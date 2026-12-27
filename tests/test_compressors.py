"""Tests for translation, LLMLingua budgets, rewriting and dataset generators."""

import sys
import tempfile
import unittest
from itertools import pairwise
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from generate_constraint_cases import generate
from generate_long_cases import generate as generate_long
from llmlingua_compress import compress_to_budget
from prepare_prompts import build_prompt
from prepare_real_long import build_records
from run_llamacpp import chat_payload, server_environment
from translate_prompts import (
    DictionaryTranslator,
    numbers,
    protect,
    restore,
    translate_text,
    translated_record,
    translated_rows,
)
from validate_dataset import validate_extraction, validate_squad


class TranslationTests(unittest.TestCase):
    sentence = "Керівник проєкту «Бурштин-49» — Ірина Романюк, бюджет 495 тис. грн."

    def test_names_titles_and_field_names_are_protected(self):
        masked, spans = protect("Вкажи name для «Ехо-19», керівник Олена Бондар у місті Львів.")
        self.assertEqual(spans, ["name", "«Ехо-19»", "Олена Бондар", "Львів"])
        self.assertEqual(restore(masked, spans).count("Олена Бондар"), 1)
        self.assertIsNone(restore(masked.replace("X2X", ""), spans))

    def test_damaged_output_falls_back_and_keeps_names_and_numbers(self):
        for broken in (lambda texts: ["Budget $1."] * len(texts), lambda t: ["" for _ in t]):
            result, stats = translate_text(self.sentence, broken)
            self.assertEqual(stats["stitched_sentences"], 1)
            for value in ("«Бурштин-49»", "Ірина Романюк", "495"):
                self.assertIn(value, result)
            self.assertEqual(numbers(result), numbers(self.sentence))

    def test_paragraphs_survive_translation(self):
        result, _ = translate_text("Перше речення.\nДруге речення.", lambda texts: list(texts))
        self.assertEqual(result, "Перше речення.\nДруге речення.")

    def test_names_are_translated_on_request_and_year_abbreviation_is_expanded(self):
        seen = []

        def translate(texts):
            seen.extend(texts)
            return list(texts)

        translate_text("Олена Бондар народилася в 1979 р. у місті Львів.", translate, False)
        self.assertEqual(seen, ["Олена Бондар народилася в 1979 року у місті Львів."])

    def test_full_translation_accepts_english_number_format_but_not_lost_numbers(self):
        text = "Температура 48,8 градуса."
        result, stats = translate_text(text, lambda t: ["It is 48.8 degrees."] * len(t), False)
        self.assertEqual((result, stats["stitched_sentences"]), ("It is 48.8 degrees.", 0))
        result, stats = translate_text(text, lambda t: ["It is hot."] * len(t), False)
        self.assertEqual(stats["stitched_sentences"], 1)
        self.assertIn("48,8", result)

    def test_dictionary_resolves_frequent_homonyms(self):
        translator = DictionaryTranslator(Path("data/processed/uk-en-dictionary.json"))
        self.assertEqual(
            translator(["більше року, ніж має робота"]), ["more year, than have work"]
        )

    def test_questions_are_also_asked_for_an_english_answer(self):
        record = {"id": "1", "context": "К.", "question": "Що?", "language": "uk"}
        rows = translated_rows(record, "squad", "translate_mt", "C.", "What?")
        self.assertEqual([r["method"] for r in rows], ["translate_mt", "translate_mt_en"])
        self.assertIn("in Ukrainian", rows[0]["prompt"])
        self.assertNotIn("in Ukrainian", rows[1]["prompt"])
        rows = translated_rows(record, "extraction", "translate_mt", "C.", "What?")
        self.assertEqual([r["method"] for r in rows], ["translate_mt"])

    def test_translated_prompt_asks_for_ukrainian_answer(self):
        record = {"id": "1", "context": "К.", "question": "Що?", "language": "uk"}
        prompt = build_prompt(translated_record(record, "C.", "What?", "squad"), "squad")
        self.assertIn("Answer briefly", prompt)
        self.assertIn("Give the answer in Ukrainian.", prompt)


class CompressionTests(unittest.TestCase):
    def test_llmlingua_rate_is_lowered_until_budget_fits(self):
        def compress(text, rate):
            words = text.split()
            return " ".join(words[: int(len(words) * min(1, rate * 1.5))])

        text, _, calls = compress_to_budget(
            compress, "word " * 100, 50, lambda t: len(t.split()), 50
        )
        self.assertLessEqual(len(text.split()), 50)
        self.assertEqual(calls, 2)

    def test_unreachable_budget_returns_shortest_result(self):
        text, _, calls = compress_to_budget(
            lambda text, rate: "a b c" if rate < 0.2 else "a b c d", "a b c d e", 1,
            lambda t: len(t.split()), 25,
        )
        self.assertEqual((text, calls), ("a b c", 2))

    def test_llamacpp_requests_are_greedy_and_uncached(self):
        payload = chat_payload("p", 7)
        self.assertEqual((payload["temperature"], payload["max_tokens"]), (0, 7))
        self.assertFalse(payload["cache_prompt"])

    def test_llamacpp_finds_neighbouring_cuda_libraries(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            for name in ("llama/llama-server", "cudart/libcudart.so.13"):
                (root / name).parent.mkdir()
                (root / name).touch()
            path = server_environment(root / "llama/llama-server")["LD_LIBRARY_PATH"]
            self.assertEqual(path.split(":")[0], str(root / "cudart"))


class DatasetTests(unittest.TestCase):
    def test_constraint_cases_are_valid_paired_and_reproducible(self):
        records = generate(4, 42)
        validate_extraction(records, Path("constraints"))
        self.assertEqual(records, generate(4, 42))
        for uk, en in zip(records[::2], records[1::2], strict=True):
            self.assertEqual(
                [i["amount"] for i in uk["expected"]["items"]],
                [i["amount"] for i in en["expected"]["items"]],
            )

    def test_negated_attribute_reference_matches_text(self):
        for record in generate(4, 42)[:8]:
            if record["language"] == "uk":
                sentences = record["context"].split("Цей товар ")
                kept = [
                    before.rsplit("«", 2 if "категор" in before else 1)[1].split("»")[0]
                    for before, after in pairwise(sentences)
                    if after.startswith("не потребує")
                ]
                self.assertEqual([i["name"] for i in record["expected"]["items"]], kept)

    def test_ideal_translation_keeps_ukrainian_answers(self):
        for record in generate_long("qa", 1, 42):
            if record["language"] == "uk" and record["answers"]:
                self.assertIn(record["answers"][0], record["ideal_translation"]["context"])

    def test_real_cases_hide_same_question_at_every_length(self):
        def article(language):
            return [
                {"id": f"{t}-{k}", "title": f"t{t}", "question": "Що?" if language == "uk" else "?",
                 "context": f"{language} fact{t} " + "word " * 200,
                 "answers": [] if k else [f"fact{t}"], "is_unanswerable": bool(k)}
                for t in range(20) for k in range(2)
            ]

        records = build_records(article("en"), article("uk"), 10, 1)
        validate_squad(records, Path("real"))
        self.assertEqual(len(records), 60)
        for offset in range(0, 60, 6):
            group = records[offset : offset + 6]
            self.assertEqual(len({r["question_id"] for r in group}), 1)
            self.assertEqual(len({r["split"] for r in group}), 1)
            self.assertLess(len(group[0]["context"]), len(group[4]["context"]))
        extended = build_records(article("en"), article("uk"), 10, 1, extra_test=6)
        self.assertEqual(extended[:60], records)
        self.assertEqual({r["split"] for r in extended[60:]}, {"test"})
        self.assertEqual(len({r["question_id"] for r in extended}), 16)


if __name__ == "__main__":
    unittest.main()
