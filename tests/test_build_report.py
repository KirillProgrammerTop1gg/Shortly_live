import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from build_report import describe, without_units


class BuildReportTest(unittest.TestCase):
    def test_units_are_dropped_only_from_a_single_number(self):
        value = {"items": [{"name": "Граніт-21", "amount": "70 кг"}, {"amount": "1,5"}]}
        self.assertEqual(
            without_units(value), {"items": [{"name": "Граніт-21", "amount": 70}, {"amount": 1.5}]}
        )

    def test_methods_must_cover_the_same_examples(self):
        row = {"id": "a", "cluster": "a", "score": 1.0, "input": 1, "output": 1, "extra": 0}
        with self.assertRaises(ValueError):
            describe({"baseline": [row], "bm25_50": [{**row, "id": "b"}]})


if __name__ == "__main__":
    unittest.main()
