import re
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from generate_long_cases import generate
from prepare_real_long import is_translated
from validate_dataset import validate_extraction, validate_squad


def parse_projects(context):
    """Recover facts from English text independently of the generator's references."""
    projects = {}
    for line in context.splitlines():
        if line.startswith("Correction"):
            name, budget = re.search(r'"(.+?)" is (\d+)', line).groups()
            projects[name]["budget"] = int(budget)
            continue
        name, manager = re.search(r'manager of project "(.+?)" is (.+?)\.', line).groups()
        budget = re.search(r"budget of project .+? is (\d+)", line)
        projects[name] = {
            "manager": manager,
            "city": re.search(r"city of (\w+)", line).group(1),
            "budget": int(budget.group(1)) if budget else None,
            "active": line.endswith("is active."),
        }
    return projects


class RealLongTests(unittest.TestCase):
    def test_untranslated_questions_are_detected(self):
        self.assertFalse(is_translated({"question": "What was Apple Talk"}))
        self.assertTrue(is_translated({"question": "Хто заснував McKinsey?"}))


class GenerateLongCasesTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.qa = generate("qa", 4, 42)
        cls.extraction = generate("extraction", 4, 42)

    def test_valid_and_reproducible(self):
        validate_squad(self.qa, Path("qa"))
        validate_extraction(self.extraction, Path("extraction"))
        self.assertEqual(self.qa, generate("qa", 4, 42))

    def test_qa_answers_match_text(self):
        for record in self.qa:
            if record["language"] != "en":
                continue
            projects = parse_projects(record["context"])
            question = record["question"]
            if record["case_type"] == "two_hop":
                manager = re.search(r"managed by (.+?) located", question).group(1)
                found = [p["city"] for p in projects.values() if p["manager"] == manager]
            else:
                project = projects[re.search(r'"(.+?)"', question).group(1)]
                value = project["city" if record["case_type"] == "coreference" else "budget"]
                found = [] if value is None else [str(value)]
            self.assertEqual(record["answers"], found, record["id"])

    def test_extraction_references_match_text(self):
        for record in self.extraction:
            if record["language"] != "en":
                continue
            excluded = re.search(r"team is located in (\w+)", record["question"])
            found = [
                {"name": n, "manager": p["manager"], "budget_thousand_uah": p["budget"]}
                for n, p in parse_projects(record["context"]).items()
                if p["active"] and not (excluded and p["city"] == excluded.group(1))
            ]
            if record["case_type"] == "ordering":
                found.sort(key=lambda p: p["budget_thousand_uah"], reverse=True)
            self.assertEqual(record["expected"]["projects"], found, record["id"])

    def test_language_pairs_share_facts(self):
        for records in (self.qa, self.extraction):
            for uk, en in zip(records[::2], records[1::2], strict=True):
                self.assertEqual((uk["language"], en["language"]), ("uk", "en"))
                self.assertEqual(uk["pair_id"], en["pair_id"])
                self.assertEqual(
                    re.findall(r"\d+", uk["context"]), re.findall(r"\d+", en["context"])
                )


if __name__ == "__main__":
    unittest.main()
