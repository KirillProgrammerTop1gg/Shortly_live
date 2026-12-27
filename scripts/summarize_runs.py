"""Summarize per-example experiment outputs by compression method."""

from __future__ import annotations

import argparse
import json
import random
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any

from judge_answers import load_judgements, verdict
from score_predictions import (
    answer_correct,
    canonical_answer,
    contains_reference,
    decision_scores,
    exact_match,
    extract_json_value,
    squad_references,
    token_f1,
    value_f1,
    value_recall,
    with_english_answers,
)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def answer_quality(record: dict[str, Any], prediction: Any, task_type: str) -> dict[str, Any]:
    if task_type == "squad":
        is_unanswerable = bool(record.get("is_unanswerable") or not record["answers"])
        if prediction is None:
            return {
                "quality": 0.0,
                "token_f1": 0.0,
                "contains_answer": 0.0,
                "is_unanswerable": is_unanswerable,
            }
        references = squad_references(record)
        answer = canonical_answer(prediction)
        return {
            "quality": exact_match(answer, references),
            "token_f1": token_f1(answer, references),
            "contains_answer": contains_reference(answer, references),
            "is_unanswerable": is_unanswerable,
        }
    parsed, raw_valid_dict, is_valid_json = extract_json_value(prediction)
    return {
        "quality": float(parsed == record["expected"]),
        "raw_valid_json": float(raw_valid_dict),
        "valid_json": float(is_valid_json),
        "valid_json_dict": float(isinstance(parsed, dict)),
        "value_recall": value_recall(parsed, record["expected"]),
        "value_f1": value_f1(parsed, record["expected"]),
        **(decision_scores(parsed, record["expected"])
           if "decision" in record["expected"] else {}),
        # The reasoning before the answer is not scored.
        **({"answer_correct": answer_correct(prediction, record["expected"])}
           if set(record["expected"]) == {"answer"} else {}),
    }


def mean_if_present(rows: list[dict[str, Any]], field: str) -> float | None:
    values = [row[field] for row in rows if isinstance(row.get(field), (int, float))]
    return statistics.mean(values) if values else None


def total_input_tokens(row: dict[str, Any]) -> int | None:
    if not isinstance(row.get("input_tokens"), (int, float)):
        return None
    compressor_tokens = row.get("compressor_input_tokens")
    extra = compressor_tokens if isinstance(compressor_tokens, (int, float)) else 0
    return int(row["input_tokens"]) + int(extra)


def total_output_tokens(row: dict[str, Any]) -> int | None:
    if not isinstance(row.get("output_tokens"), (int, float)):
        return None
    compressor_tokens = row.get("compressor_output_tokens")
    extra = compressor_tokens if isinstance(compressor_tokens, (int, float)) else 0
    return int(row["output_tokens"]) + int(extra)


def paired_bootstrap(
    differences: list[float],
    samples: int = 2000,
    seed: int = 42,
    clusters: list[str] | None = None,
) -> tuple[float, float] | None:
    """Return the 95% percentile interval of the mean paired difference.

    Rows of one cluster, such as one question at several lengths, are not independent, so
    whole clusters are resampled.
    """
    grouped: dict[Any, list[float]] = defaultdict(list)
    for index, difference in enumerate(differences):
        grouped[clusters[index] if clusters else index].append(difference)
    if len(grouped) < 2:
        return None
    totals = [(sum(values), len(values)) for values in grouped.values()]
    rng = random.Random(seed)
    means = []
    for _ in range(samples):
        drawn = rng.choices(totals, k=len(totals))
        means.append(sum(total for total, _ in drawn) / sum(count for _, count in drawn))
    means.sort()
    return means[int(0.025 * samples)], means[int(0.975 * samples) - 1]


def compare_with_baseline(
    rows: list[dict[str, Any]], baseline: list[dict[str, Any]], field: str
) -> dict[str, Any]:
    """Compare a method with the baseline on the examples that both answered."""
    reference = {row["id"]: row[field] for row in baseline}
    paired = [
        row for row in rows
        if row["id"] in reference and row.get(field) is not None
        and reference[row["id"]] is not None
    ]
    differences = [float(row[field]) - float(reference[row["id"]]) for row in paired]
    clusters = [row.get("cluster", row["id"]) for row in paired]
    interval = paired_bootstrap(differences, clusters=clusters)
    return {
        f"{field}_diff": statistics.fmean(differences) if differences else None,
        f"{field}_diff_ci95": list(interval) if interval else None,
        "paired_examples": len(differences),
        "paired_clusters": len(set(clusters)),
    }


def average_repeats(runs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Merge repeated measurements of one example, averaging numeric fields."""
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    seen = set()
    for run in runs:
        key = (run["method"], run["id"], run.get("repeat", 0))
        if key in seen:
            raise ValueError(f"Duplicate result for method={key[0]}, id={key[1]}")
        seen.add(key)
        grouped[key[:2]].append(run)
    merged = []
    for rows in grouped.values():
        first = dict(rows[0])
        gpu = [row.get("answer_gpu") or {} for row in rows]
        first["gpu_energy_net_joules"] = mean_if_present(gpu, "gpu_energy_net_joules")
        for field in ("answer_seconds", "end_to_end_seconds", "gpu_energy_joules_est"):
            first[field] = mean_if_present(rows, field)
        merged.append(first)
    return merged


def summarize_group(scored: list[dict[str, Any]], task_type: str) -> list[dict[str, Any]]:
    """Summarize every method over one set of examples."""
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in scored:
        grouped[row["method"]].append(row)
    example_count = len({row["id"] for row in scored})

    baseline_rows = grouped.get("baseline")
    baseline_mean_total_input = (
        mean_if_present(baseline_rows, "total_input_tokens") if baseline_rows else None
    )
    baseline_mean_answer_input = (
        mean_if_present(baseline_rows, "input_tokens") if baseline_rows else None
    )

    summary = []
    for method, rows in sorted(grouped.items()):
        answer_cost = mean_if_present(rows, "cost")
        compressor_cost = mean_if_present(rows, "compressor_cost")
        mean_in = mean_if_present(rows, "input_tokens")
        mean_tot_in = mean_if_present(rows, "total_input_tokens")
        item: dict[str, Any] = {
            "method": method,
            "examples": len(rows),
            "dataset_examples": example_count,
            "coverage": len(rows) / example_count,
            "quality": statistics.mean(row["quality"] for row in rows),
            "mean_input_tokens": mean_in,
            "mean_output_tokens": mean_if_present(rows, "output_tokens"),
            "mean_total_input_tokens": mean_tot_in,
            "mean_total_output_tokens": mean_if_present(rows, "total_output_tokens"),
            "mean_total_tokens": mean_if_present(rows, "total_tokens"),
            "answer_input_savings_vs_baseline_pct": (
                100.0 * (baseline_mean_answer_input - mean_in) / baseline_mean_answer_input
                if (baseline_mean_answer_input and mean_in is not None)
                else None
            ),
            "total_input_savings_vs_baseline_pct": (
                100.0 * (baseline_mean_total_input - mean_tot_in) / baseline_mean_total_input
                if (baseline_mean_total_input and mean_tot_in is not None)
                else None
            ),
            "mean_compression_seconds": mean_if_present(rows, "compression_seconds"),
            "mean_compressor_input_tokens": mean_if_present(rows, "compressor_input_tokens"),
            "mean_compressor_output_tokens": mean_if_present(rows, "compressor_output_tokens"),
            "mean_compressor_seconds": mean_if_present(rows, "compressor_seconds"),
            "mean_answer_seconds": mean_if_present(rows, "answer_seconds"),
            "mean_end_to_end_seconds": mean_if_present(rows, "end_to_end_seconds"),
            "median_end_to_end_seconds": (
                statistics.median(
                    row["end_to_end_seconds"]
                    for row in rows
                    if isinstance(row.get("end_to_end_seconds"), (int, float))
                )
                if any(isinstance(row.get("end_to_end_seconds"), (int, float)) for row in rows)
                else None
            ),
            "mean_answer_cost": answer_cost,
            "mean_compressor_cost": compressor_cost,
            "mean_total_cost": mean_if_present(rows, "total_cost"),
            "sum_gpu_energy_joules_est": (
                sum(row["gpu_energy_joules_est"] for row in rows)
                if all(
                    isinstance(row.get("gpu_energy_joules_est"), (int, float))
                    for row in rows
                )
                else None
            ),
            "peak_gpu_memory_mib": (
                max(row["gpu_memory_peak_mib"] for row in rows)
                if all(
                    isinstance(row.get("gpu_memory_peak_mib"), (int, float))
                    for row in rows
                )
                else None
            ),
        }
        if task_type == "squad":
            ans_rows = [row for row in rows if not row["is_unanswerable"]]
            unk_rows = [row for row in rows if row["is_unanswerable"]]
            item["token_f1"] = statistics.mean(row["token_f1"] for row in rows)
            item["judged"] = mean_if_present(rows, "judged")
            item["judged_coverage"] = statistics.mean(row.get("judged") is not None for row in rows)
            item["answerable_judged"] = mean_if_present(ans_rows, "judged")
            item["unanswerable_judged"] = mean_if_present(unk_rows, "judged")
            item["answerable_em"] = (
                statistics.mean(row["quality"] for row in ans_rows) if ans_rows else None
            )
            item["answerable_f1"] = (
                statistics.mean(row["token_f1"] for row in ans_rows) if ans_rows else None
            )
            item["answerable_contains"] = (
                statistics.mean(row["contains_answer"] for row in ans_rows)
                if ans_rows
                else None
            )
            item["unanswerable_em"] = (
                statistics.mean(row["quality"] for row in unk_rows) if unk_rows else None
            )
        else:
            item["raw_valid_json"] = statistics.mean(row["raw_valid_json"] for row in rows)
            item["valid_json"] = statistics.mean(row["valid_json"] for row in rows)
            item["valid_json_dict"] = statistics.mean(
                row["valid_json_dict"] for row in rows
            )
            item["value_recall"] = statistics.mean(row["value_recall"] for row in rows)
            item["value_f1"] = statistics.mean(row["value_f1"] for row in rows)
            if "answer_correct" in rows[0]:
                item["answer_correct"] = mean_if_present(rows, "answer_correct")
            if "decision_correct" in rows[0]:
                item["decision_correct"] = mean_if_present(rows, "decision_correct")
                item["facts_correct"] = mean_if_present(rows, "facts_correct")
        item["truncated"] = statistics.mean(bool(row.get("truncated")) for row in rows)
        item["mean_gpu_energy_net_joules"] = mean_if_present(rows, "gpu_energy_net_joules")
        if baseline_rows and method != "baseline":
            fields = ("token_f1",) if task_type == "squad" else ("value_f1",)
            if item.get("judged") is not None:
                fields = ("judged", *fields)
            if "decision_correct" in rows[0]:
                fields = ("decision_correct", "facts_correct", *fields)
            if "answer_correct" in rows[0]:
                fields = ("answer_correct", *fields)
            for field in ("quality", *fields):
                item.update(compare_with_baseline(rows, baseline_rows, field))
        summary.append(item)
    if task_type == "squad":
        # Reference point: a model that ignores the context and never answers.
        unanswerable = {row["id"] for row in scored if row["is_unanswerable"]}
        summary.append({
            "method": "always_unknown",
            "examples": example_count,
            "quality": len(unanswerable) / example_count,
            "token_f1": len(unanswerable) / example_count,
            "judged": len(unanswerable) / example_count,
        })
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--type", choices=("squad", "extraction"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--judgements", type=Path,
                        help="Verdicts of judge_answers.py for question answering.")
    parser.add_argument("--split", choices=("dev", "test"))
    parser.add_argument(
        "--group-by", nargs="+", default=[],
        help="Record fields to group by, such as language length_tier case_type.",
    )
    args = parser.parse_args()

    records = with_english_answers(read_jsonl(args.dataset))
    judgements = load_judgements(args.judgements) if args.judgements else {}
    scored = []
    for run in average_repeats(read_jsonl(args.runs)):
        if run["id"] not in records:
            raise ValueError(f"Unknown example id in run data: {run['id']}")
        record = records[run["id"]]
        if args.split and record.get("split", "test") != args.split:
            continue
        if record.get("ambiguous"):
            continue
        judged = (
            {"judged": verdict(record, run.get("prediction"), judgements)}
            if args.type == "squad" and args.judgements else {}
        )
        total_in, total_out = total_input_tokens(run), total_output_tokens(run)
        scored.append({
            **run,
            **answer_quality(record, run.get("prediction"), args.type),
            **judged,
            "total_input_tokens": total_in,
            "total_output_tokens": total_out,
            "total_tokens": (
                total_in + total_out if total_in is not None and total_out is not None else None
            ),
            "cluster": record.get("question_id") or record.get("pair_id") or run["id"],
            "group": {field: record.get(field) for field in args.group_by},
        })

    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in scored:
        groups[json.dumps(row["group"], ensure_ascii=False)].append(row)
    unjudged = sum("judged" in row and row["judged"] is None for row in scored)
    if unjudged:
        raise SystemExit(f"{unjudged} answers are not judged, run judge_answers.py first")
    summary = []
    for key, rows in sorted(groups.items()):
        for item in summarize_group(rows, args.type):
            summary.append({**json.loads(key), **item})

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {len(summary)} summary rows to {args.output}")


if __name__ == "__main__":
    main()
