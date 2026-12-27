"""Engine-independent experiment loop shared by the inference runners."""

from __future__ import annotations

import json
import subprocess
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from gpu_monitor import GpuMonitor

# (prompt, prompt_row) -> (prediction, input_tokens, output_tokens)
Answer = Callable[[str, dict[str, Any]], tuple[str, int, int]]


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def existing_run_keys(path: Path) -> set[tuple[str, str, int]]:
    if not path.exists():
        return set()
    return {(row["method"], row["id"], row.get("repeat", 0)) for row in read_jsonl(path)}


def rotate_methods(prompts: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Rotate the method order per example so that no method always runs first."""
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in prompts:
        grouped.setdefault(row["id"], []).append(row)
    ordered = []
    for index, rows in enumerate(grouped.values()):
        shift = index % len(rows)
        ordered.extend(rows[shift:] + rows[:shift])
    return ordered


def select_prompts(
    prompts: list[dict[str, Any]],
    split: str | None = None,
    methods: list[str] | None = None,
    limit_examples: int | None = None,
    language: str | None = None,
) -> list[dict[str, Any]]:
    """Filter prompt rows; records without a split belong to test."""
    if split:
        prompts = [
            row for row in prompts
            if row.get("source_record", {}).get("split", "test") == split
        ]
    if methods:
        prompts = [row for row in prompts if row["method"] in methods]
    if language:
        prompts = [
            row for row in prompts if row.get("source_record", {}).get("language") == language
        ]
    if limit_examples is not None:
        allowed = set(list(dict.fromkeys(row["id"] for row in prompts))[:limit_examples])
        prompts = [row for row in prompts if row["id"] in allowed]
    return prompts


def git_commit() -> str | None:
    """Return the current commit, marked when the scripts have local changes."""
    root = Path(__file__).resolve().parents[1]
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=root, check=True, capture_output=True, text=True,
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "status", "--porcelain", "scripts"],
            cwd=root, check=True, capture_output=True, text=True,
        ).stdout.strip()
    except (subprocess.SubprocessError, OSError):
        return None
    return commit + ("-dirty" if dirty else "")


def run_prompts(
    prompts: list[dict[str, Any]],
    answer: Answer,
    output: Path,
    metadata: dict[str, Any],
    max_new_tokens: int,
    resume: bool = False,
    repeats: int = 1,
    precise_energy: bool = False,
    idle_watts: float | None = None,
    process_id: int | None = None,
) -> int:
    """Answer every prompt and append one measured JSONL row per call."""
    completed = existing_run_keys(output) if resume else set()
    pending = [
        (repeat, row)
        for repeat in range(repeats)
        for row in rotate_methods(prompts)
        if (row["method"], row["id"], repeat) not in completed
    ]
    if not pending:
        return 0
    # The first calls compile kernels and fill caches, so they are not recorded.
    for _, row in pending[:2]:
        answer(row["prompt"], row)

    metadata = {**metadata, "max_new_tokens": max_new_tokens, "commit": git_commit()}
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("a" if resume else "w", encoding="utf-8") as handle:
        for repeat, row in pending:
            monitor = GpuMonitor(
                precise_energy=precise_energy, idle_watts=idle_watts, process_id=process_id
            )
            with monitor:
                started = time.perf_counter()
                prediction, input_tokens, output_tokens = answer(row["prompt"], row)
                answer_seconds = time.perf_counter() - started
            gpu = monitor.metrics()
            compressor = {k: v for k, v in row.items() if k.startswith("compressor_")}
            compression_seconds = row.get("compression_seconds") or 0.0
            handle.write(json.dumps({
                "id": row["id"],
                "method": row["method"],
                "repeat": repeat,
                "prediction": prediction,
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "truncated": output_tokens >= max_new_tokens,
                "answer_seconds": answer_seconds,
                "compression_seconds": compression_seconds,
                "end_to_end_seconds": (
                    compression_seconds
                    + (compressor.get("compressor_seconds") or 0.0)
                    + answer_seconds
                ),
                "answer_gpu": gpu,
                "gpu_energy_joules_est": gpu["gpu_energy_joules_est"],
                "gpu_memory_peak_mib": gpu["gpu_memory_peak_mib"],
                **compressor,
                **metadata,
            }, ensure_ascii=False) + "\n")
            handle.flush()
    return len(pending)
