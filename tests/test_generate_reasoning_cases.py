"""Tests for the logic, math, abstract and programming tasks."""

import itertools
import json
import re
import sys
import unittest
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from generate_reasoning_cases import BUGS, DOMAINS, SPECIFICATIONS, generate, run_code
from prepare_prompts import build_prompt
from score_predictions import answer_correct
from translate_prompts import translate_text
from validate_dataset import validate_extraction


def by_type(domain, case_type):
    return [r for r in generate(domain) if r["case_type"] == case_type]


class ReasoningCasesTests(unittest.TestCase):
    def test_valid_reproducible_and_unique(self):
        for domain in DOMAINS:
            records = generate(domain)
            validate_extraction(records, Path(domain))
            self.assertEqual(records, generate(domain))
            self.assertEqual(Counter(r["split"] for r in records), {"dev": 15, "test": 45})
            self.assertEqual(len({r["context"] + r["question"] for r in records}), 60)

    def test_both_languages_state_the_same_numbers(self):
        for domain in DOMAINS:
            for record in generate(domain):
                english = record["ideal_translation"]
                for field in ("context", "question"):
                    self.assertEqual(Counter(re.findall(r"\d+", record[field])),
                                     Counter(re.findall(r"\d+", english[field])), record["id"])

    def test_ordering_solved_from_text(self):
        for record in by_type("logic", "ordering"):
            text = record["ideal_translation"]["context"]
            teams = re.findall(r'"(\w+)"', text.split("There were no ties")[0])
            earlier = re.findall(r'"(\w+)" finished earlier than team "(\w+)"', text)
            after = re.findall(r'"(\w+)" finished immediately after team "(\w+)"', text)
            places = [
                order for order in itertools.permutations(teams)
                if all(order.index(a) < order.index(b) for a, b in earlier)
                and all(order.index(a) == order.index(b) + 1 for a, b in after)
            ]
            self.assertEqual(len(places), 1)
            asked = re.search(r'"(\w+)"', record["ideal_translation"]["question"]).group(1)
            self.assertEqual(places[0].index(asked) + 1, record["expected"]["answer"])

    def test_labels_solved_from_text(self):
        for record in by_type("logic", "one_true_label"):
            text = record["ideal_translation"]["context"]
            labels = re.findall(r"on the (\w+) box says: the prize is (not )?in the (\w+) box", text)
            boxes = [box for box, _, _ in labels]
            found = [box for box in boxes
                     if sum((target == box) != bool(no) for _, no, target in labels) == 1]
            self.assertEqual([boxes.index(b) + 1 for b in found], [record["expected"]["answer"]])

    def test_math_solved_from_text(self):
        for record in by_type("math", "motion"):
            distance, first, second, head = (
                int(re.search(pattern, record["ideal_translation"]["context"]).group(1))
                for pattern in (r"is (\d+) km", r"drives at (\d+)", r"second at (\d+)", r"left (\d+)"))
            self.assertEqual((distance - first * head) / (first + second),
                             record["expected"]["answer"])
        for record in by_type("math", "extra_data"):
            text = record["ideal_translation"]["context"]
            plans = re.findall(r"costs (\d+) UAH a month plus (\d+) UAH", text)
            used = int(re.search(r"uses (\d+) gigabytes", text).group(1))
            costs = [int(base) + int(unit) * used for base, unit in plans]
            self.assertEqual(abs(costs[0] - costs[1]), record["expected"]["answer"])

    def test_code_answers_come_from_the_shown_code(self):
        for case_type in ("loop_output", "branch_output", "list_output"):
            for record in by_type("code", case_type):
                code = re.search(r"```python\n(.*)\n```", record["context"], re.DOTALL).group(1)
                self.assertEqual(run_code(code), record["expected"]["answer"])

    def test_each_bug_changes_the_result(self):
        inputs = {"contains": ([1, 2], 5), "count_above": ([3, 9, 12], 5), "series": (4,),
                  "absolute": (-3,), "factorial": (4,)}
        for _, lines, wrong, text in BUGS:
            name = re.match(r"def (\w+)", lines[0]).group(1)
            broken = [text if n == wrong else line for n, line in enumerate(lines, 1)]
            results = []
            for version in (lines, broken):
                scope = {}
                exec("\n".join(version), scope)  # noqa: S102 - our own code
                results.append(scope[name](*inputs.get(name, ([4, 7, 8, 10],))))
            self.assertNotEqual(*results, name)
        # The search must also report a missing number.
        self.assertNotIn("return True", BUGS[5][1][4])

    def test_only_one_variant_matches_each_specification(self):
        values = range(-20, 130)
        for text, conditions in SPECIFICATIONS:
            chosen = [[v for v in values if eval(c, {"v": v})] for c in conditions]
            self.assertNotEqual(chosen[0], chosen[1], text)
            self.assertNotEqual(chosen[0], chosen[2], text)

    def test_prompt_translation_and_scoring(self):
        record = generate("code")[0]
        self.assertIn("Розв'яжи завдання", build_prompt(record, "extraction"))
        code = re.search(r"\n```.*```", record["context"], re.DOTALL).group()
        translated, _ = translate_text(record["context"], lambda s: ["Text."] * len(s))
        self.assertTrue(translated.endswith(code))
        self.assertNotRegex(translated, "[а-яіїє]")
        seen = []

        def fake(sentences):
            seen.extend(sentences)
            return [s.replace("#", "") for s in sentences]

        text = "Щоб обчислити a # b, числа додають. Чому дорівнює (9 # 5) # 5? Минуло 3 год, 60 км/год."
        translated, _ = translate_text(text, fake)
        self.assertIn("a # b", translated)
        self.assertIn("(9 # 5) # 5", translated)
        self.assertIn("3 годин, 60 км/год", " ".join(seen))
        self.assertEqual(answer_correct({"reason": "x", "answer": "7"}, {"answer": 7}), 1.0)
        self.assertEqual(answer_correct({"reason": "7"}, {"answer": 7}), 0.0)
        self.assertEqual(answer_correct(json.loads("[7]"), {"answer": 7}), 0.0)
        broken = '{"reason": "3 + 4 = 7\nanswer": 7\n}'
        self.assertEqual(answer_correct(broken, {"answer": 7}), 1.0)
        self.assertEqual(answer_correct(broken, {"answer": 3}), 0.0)
        self.assertEqual(answer_correct('{"reason": "it is 7', {"answer": 7}), 0.0)


if __name__ == "__main__":
    unittest.main()
