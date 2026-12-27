"""Tests for the shared run loop, energy monitor, and summary statistics."""

import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import gpu_monitor
from run_common import read_jsonl, rotate_methods, run_prompts, select_prompts
from score_predictions import exact_match, value_f1
from summarize_runs import (
    answer_quality,
    average_repeats,
    paired_bootstrap,
    summarize_group,
)


def prompt(example, method, **extra):
    return {"id": example, "method": method, "prompt": f"{example}-{method}", **extra}


class RunLoopTests(unittest.TestCase):
    def test_methods_rotate_between_examples(self):
        rows = [prompt(e, m) for e in "12" for m in ("a", "b", "c")]
        self.assertEqual([r["method"] for r in rotate_methods(rows)], list("abcbca"))

    def test_warm_up_is_not_recorded_and_resume_skips_done_rows(self):
        calls = []

        def answer(text, _):
            calls.append(text)
            return "ok", 10, 4

        rows = [prompt("1", "a", compressor_seconds=2.0), prompt("1", "b")]
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder) / "runs.jsonl"
            run_prompts(rows, answer, output, {"engine": "fake"}, 4, repeats=2)
            saved = read_jsonl(output)
            self.assertEqual(len(calls), 6)
            self.assertEqual(len(saved), 4)
            self.assertTrue(saved[0]["truncated"])
            self.assertGreaterEqual(saved[0]["end_to_end_seconds"], 2.0)
            self.assertEqual(saved[0]["engine"], "fake")
            self.assertEqual(
                run_prompts(rows, answer, output, {}, 4, resume=True, repeats=2), 0
            )

    def test_select_prompts_limits_examples_and_split(self):
        rows = [
            prompt(e, m, source_record={"split": s})
            for e, s in (("1", "dev"), ("2", "test"), ("3", "test")) for m in "ab"
        ]
        chosen = select_prompts(rows, "test", ["a"], 1)
        self.assertEqual([(r["id"], r["method"]) for r in chosen], [("2", "a")])


class GpuMonitorTests(unittest.TestCase):
    def test_energy_comes_from_counter_and_subtracts_idle(self):
        with mock.patch.object(gpu_monitor.GpuMonitor, "_open_device", return_value=object()), \
             mock.patch.object(gpu_monitor.GpuMonitor, "_energy_millijoules", return_value=0):
            monitor = gpu_monitor.GpuMonitor(idle_watts=10)
        monitor.samples = [{"utilization_pct": 50, "memory_mib": 100.0, "power_watts": 5,
                            "time": 0.0, "process_memory_mib": None}]
        monitor._start, monitor._end = (0.0, 1_000), (2.0, 101_000)
        metrics = monitor.metrics()
        self.assertEqual(metrics["gpu_energy_joules_est"], 100.0)
        self.assertEqual(metrics["gpu_energy_net_joules"], 80.0)

    def test_missing_gpu_reports_nulls(self):
        with mock.patch.object(gpu_monitor.GpuMonitor, "_open_device", return_value=None), \
             gpu_monitor.GpuMonitor() as monitor:
            pass
        self.assertFalse(monitor.metrics()["gpu_metrics_available"])
        self.assertIsNone(monitor.metrics()["gpu_energy_joules_est"])


class SummaryTests(unittest.TestCase):
    def test_bootstrap_interval_brackets_mean_and_is_reproducible(self):
        low, high = paired_bootstrap([0, 1, 1, 0, 1, 1, 0, 1])
        self.assertLess(low, 0.625)
        self.assertGreater(high, 0.625)
        self.assertEqual((low, high), paired_bootstrap([0, 1, 1, 0, 1, 1, 0, 1]))

    def test_bootstrap_resamples_whole_clusters(self):
        differences = [1.0] * 6 + [0.0] * 6
        clusters = ["a"] * 6 + ["b"] * 6
        self.assertEqual(paired_bootstrap(differences, clusters=clusters), (0.0, 1.0))
        low, high = paired_bootstrap(differences)
        self.assertTrue(0.0 < low < high < 1.0)
        self.assertIsNone(paired_bootstrap([1.0, 0.0], clusters=["a", "a"]))

    def test_group_summary_has_paired_difference_and_unknown_reference(self):
        rows = []
        for i in range(4):
            record = {"answers": ["x"] if i < 3 else [], "is_unanswerable": i == 3}
            for method, prediction in (("baseline", "x"), ("bm25", "UNKNOWN")):
                rows.append({"id": str(i), "method": method, "input_tokens": 10,
                             "end_to_end_seconds": 1.0,
                             **answer_quality(record, prediction, "squad")})
        summary = {row["method"]: row for row in summarize_group(rows, "squad")}
        self.assertEqual(summary["bm25"]["quality_diff"], -0.5)
        self.assertEqual(summary["bm25"]["paired_examples"], 4)
        self.assertEqual(summary["always_unknown"]["quality"], 0.25)

    def test_repeats_are_averaged(self):
        rows = [{"id": "1", "method": "a", "repeat": r, "answer_seconds": s}
                for r, s in ((0, 1.0), (1, 3.0))]
        self.assertEqual(average_repeats(rows)[0]["answer_seconds"], 2.0)
        with self.assertRaises(ValueError):
            average_repeats([rows[0], rows[0]])

    def test_value_f1_penalizes_extra_items_and_quotes_are_ignored(self):
        self.assertEqual(value_f1({"a": 1, "b": 2}, {"a": 1}), 2 / 3)
        self.assertEqual(exact_match("«Львів».", ["Львів"]), 1.0)


if __name__ == "__main__":
    unittest.main()
