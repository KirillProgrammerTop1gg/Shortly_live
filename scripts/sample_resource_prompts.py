"""Pick a small balanced sample of Ukrainian test prompts for time and energy runs."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

from prepare_prompts import read_jsonl

ROOT = Path(__file__).resolve().parents[1]
COMMON = ("baseline", "bm25_50", "llmlingua2_50", "translate_dict")
QA = (*COMMON, "translate_mt_en", "translate_mt_en+bm25_50")
OTHER = (*COMMON, "translate_mt", "translate_mt+bm25_50")
# Group: datasets, the field to balance, examples per value of that field, methods.
GROUPS = {
    "real-long-qa": (("real-long-qa",), "length_tier", 5, QA),
    "constraint-extraction": (("constraint-extraction",), "case_type", 2, OTHER),
    "reasoning": (
        ("logic-tasks", "math-tasks", "abstract-tasks", "code-tasks"), "case_type", 1, OTHER
    ),
}


def pick(records: list[dict[str, Any]], field: str, per_value: int) -> list[dict[str, Any]]:
    """Take the first unambiguous Ukrainian test records for each value of the field."""
    taken: Counter[str] = Counter()
    chosen = []
    for record in records:
        if (record["language"], record["split"]) != ("uk", "test") or record.get("ambiguous"):
            continue
        if taken[record[field]] < per_value:
            taken[record[field]] += 1
            chosen.append(record)
    return chosen


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompts", type=Path, default=ROOT / "results/prompts")
    parser.add_argument("--output", type=Path, default=ROOT / "results/resources/sample")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    for group, (datasets, field, per_value, methods) in GROUPS.items():
        records, prompts = [], []
        for name in datasets:
            chosen = pick(read_jsonl(ROOT / f"data/processed/{name}.jsonl"), field, per_value)
            ids = {record["id"] for record in chosen}
            records += chosen
            prompts += [
                row
                for part in ("rules", "llmlingua", "translate")
                for row in read_jsonl(args.prompts / name / f"{part}.jsonl")
                if row["id"] in ids and row["method"] in methods
            ]
        if len(prompts) != len(records) * len(methods):
            raise SystemExit(f"{group}: {len(prompts)} prompts for {len(records)} examples")
        for kind, rows in (("records", records), ("prompts", prompts)):
            with (args.output / f"{group}.{kind}.jsonl").open("w", encoding="utf-8") as stream:
                stream.writelines(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
        print(f"{group}: {len(records)} examples, {len(prompts)} prompts")


if __name__ == "__main__":
    main()
