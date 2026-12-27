import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from summarize_resources import summarize


def run(method, seconds, joules, example="a"):
    return {
        "id": example,
        "method": method,
        "answer_seconds": seconds,
        "answer_gpu": {"gpu_energy_net_joules": joules},
        "input_tokens": 10,
        "output_tokens": 2,
    }


class SummarizeResourcesTests(unittest.TestCase):
    def test_adds_compressor_cost_and_averages_repeats(self):
        rows = [run("baseline", 2, 100), run("translate_mt", 0.5, 20), run("translate_mt", 1.5, 40)]
        compressors = {
            "translate_mt_cpu": [{"id": "a", "seconds": 4, "gpu_energy_net_joules": None}],
            "translate_mt_cuda": [{"id": "a", "seconds": 0.5, "gpu_energy_net_joules": 10}],
        }
        base, cpu, gpu = summarize(rows, compressors)
        self.assertEqual((base["seconds"], base["joules_ratio"]), (2, 1))
        self.assertEqual((cpu["seconds"], cpu["joules"]), (5, 30))
        self.assertEqual((gpu["seconds_ratio"], gpu["joules_ratio"]), (0.75, 0.4))

    def test_rejects_methods_with_other_examples(self):
        with self.assertRaises(ValueError):
            summarize([run("baseline", 1, 1), run("bm25_50", 1, 1, "b")], {"bm25_50": []})


if __name__ == "__main__":
    unittest.main()
