"""Compute every number of the thesis from the raw runs and save it to reports/results.json."""

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

from score_predictions import (
    answer_correct,
    decision_scores,
    extract_json_value,
    value_f1,
    with_english_answers,
)
from summarize_resources import read_jsonl, summarize
from summarize_runs import average_repeats, compare_with_baseline, load_judgements, verdict

MODELS = {
    "Qwen2.5 14B": "qwen2.5-14b-instruct-q4_k_m",
    "Qwen2.5 7B": "qwen2.5-7b-instruct-q4_k_m",
    "Qwen3.5 9B": "Qwen3.5-9B-Q4_K_M",
    "Qwen3.5 4B": "Qwen3.5-4B-Q4_K_M",
    "Qwen3.5 2B": "Qwen3.5-2B-Q4_K_M",
    "Gemma 3 4B": "gemma-3-4b-it-Q4_K_M",
    "Gemma 4 E4B": "gemma-4-E4B-it-Q4_K_M",
    "Llama 3.2 3B": "Llama-3.2-3B-Instruct-Q4_K_M",
    "Phi-3.5 Mini": "Phi-3.5-mini-instruct-Q4_K_M",
}
RESOURCES = {
    "Qwen2.5 14B": "qwen2.5-14b", "Qwen2.5 7B": "qwen2.5-7b", "Qwen3.5 9B": "qwen3.5-9B",
    "Qwen3.5 4B": "qwen3.5-4B", "Qwen3.5 2B": "qwen3.5-2B",
}
QUESTIONS = ("real-long-qa", "long-qa", "native-qa")
REASONING = ("logic-tasks", "math-tasks", "abstract-tasks", "code-tasks")
NUMBER_WITH_UNIT = re.compile(r"\s*(-?\d+(?:[.,]\d+)?)\s*(?:[^\W\d_]+\.?|%)?\s*$")


def without_units(value):
    """Read "70 кг" as 70: the amount is right even if the format is not."""
    if isinstance(value, dict):
        return {key: without_units(item) for key, item in value.items()}
    if isinstance(value, list):
        return [without_units(item) for item in value]
    if isinstance(value, str) and (match := NUMBER_WITH_UNIT.match(value)):
        number = float(match[1].replace(",", "."))
        return int(number) if number.is_integer() else number
    return value


def quality(dataset, record, prediction, judgements):
    if dataset in QUESTIONS:
        return verdict(record, prediction, judgements)
    if dataset in REASONING:
        return float(answer_correct(prediction, record["expected"]))
    parsed = extract_json_value(prediction)[0]
    if dataset == "decision-rules":
        return float(decision_scores(parsed, record["expected"])["decision_correct"])
    return value_f1(without_units(parsed), without_units(record["expected"]))


def load_rows(root, data, dataset, model, judge="labels"):
    """Scored Ukrainian test rows of one dataset and model, grouped by method.

    One judge scores every question dataset: "labels" are the verdicts of Claude, given
    without seeing the method, the model or the other judge; "qwen" is the local model.
    """
    records = with_english_answers(read_jsonl(data / f"{dataset}.jsonl"))
    judgements = load_judgements(
        data.parent / dataset / "labels.jsonl" if judge == "labels"
        else root / "judgements" / f"{dataset}.jsonl"
    )
    methods = defaultdict(list)
    for run in average_repeats(read_jsonl(root / "runs" / model / f"{dataset}.jsonl")):
        record = records[run["id"]]
        if record["language"] != "uk" or record.get("split") != "test" or record.get("ambiguous"):
            continue
        methods[run["method"]].append({
            "id": run["id"],
            "cluster": record.get("question_id") or record.get("pair_id") or run["id"],
            "tier": record.get("length_tier"),
            "genre": record.get("genre"),
            "score": quality(dataset, record, run["prediction"], judgements),
            "input": run["input_tokens"],
            "output": run["output_tokens"],
            "extra": (run.get("compressor_input_tokens") or 0)
            + (run.get("compressor_output_tokens") or 0),
        })
    return methods


def describe(methods):
    """One summary per method: score, change from the baseline and tokens."""
    base = methods["baseline"]
    if any(row["score"] is None for rows in methods.values() for row in rows):
        unscored = [name for name, rows in methods.items()
                    if any(row["score"] is None for row in rows)]
        print("Skipping methods with answers nobody scored:", ", ".join(unscored))
        methods = {name: rows for name, rows in methods.items() if name not in unscored}
    result = {}
    for name, rows in methods.items():
        ids, expected = ({row["id"] for row in group} for group in (rows, base))
        if ids < expected:  # a side method that was not run on the added tasks
            print(f"Skipping {name}: {len(ids)} of {len(expected)} examples")
            continue
        if ids != expected:
            raise ValueError(f"{name} has other examples than the baseline")
        size = len(rows)
        low, high = (0, 0) if name == "baseline" else compare_with_baseline(
            rows, base, "score")["score_diff_ci95"]
        result[name] = {
            "n": size,
            "score": 100 * sum(row["score"] for row in rows) / size,
            "ci": [100 * low, 100 * high],
            "sign": "↓" if high < 0 else "↑" if low > 0 else "",
            "input": sum(row["input"] for row in rows) / size,
            "input_percent": 100 * sum(row["input"] for row in rows)
            / sum(row["input"] for row in base),
            "output": sum(row["output"] for row in rows) / size,
            "compressor_tokens": sum(row["extra"] for row in rows) / size,
        }
    return result


def average_models(by_model):
    """Average each example over the models, so that a question counts once."""
    shared = set.intersection(*(set(methods) for methods in by_model))
    result = {}
    for name in shared:
        groups = defaultdict(list)
        for methods in by_model:
            for row in methods[name]:
                groups[row["id"]].append(row)
        result[name] = [
            {**rows[0], **{key: sum(row[key] for row in rows) / len(rows)
                           for key in ("score", "input", "output", "extra")}}
            for rows in groups.values() if len(rows) == len(by_model)
        ]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--data", type=Path, default=Path("data/processed"))
    parser.add_argument("--output", type=Path, default=Path("reports/results.json"))
    parser.add_argument("--judge", choices=("labels", "qwen"), default="labels",
                        help="Who scores the question datasets.")
    args = parser.parse_args()

    report = {"quality": {}, "by_length": {}, "lemmas": {}, "tokens": {}, "origins": {},
              "resources": {}}
    questions = defaultdict(list)
    for title, model in MODELS.items():
        report["quality"][title] = scores = {}
        reasoning = defaultdict(list)
        report["lemmas"][title] = {}
        for dataset in (*QUESTIONS, "long-extraction", "constraint-extraction",
                        "decision-rules", *REASONING):
            if not (args.results / "runs" / model / f"{dataset}.jsonl").exists():
                print(f"{title}: no runs for {dataset}")
                continue
            methods = load_rows(args.results, args.data, dataset, model, args.judge)
            scores[dataset] = describe(methods)
            size = sum(row["input"] for row in methods["baseline"])
            report["tokens"].setdefault(title, {})[dataset] = {
                name: 100 * sum(row["input"] for row in rows) / size
                for name, rows in methods.items() if len(rows) == len(methods["baseline"])}
            if dataset in QUESTIONS:
                questions[dataset].append(
                    {name: rows for name, rows in methods.items() if name in scores[dataset]})
            if "bm25_lemma_50" in scores[dataset]:  # lemmas against BM25 without them
                report["lemmas"][title][dataset] = describe({
                    "baseline": methods["bm25_50"], "bm25_lemma_50": methods["bm25_lemma_50"],
                })["bm25_lemma_50"]
            if dataset in REASONING:
                for name, rows in methods.items():
                    reasoning[name] += rows
            if dataset == "real-long-qa":
                report["by_length"][title] = {
                    tier: describe({
                        name: [row for row in rows if row["tier"] == tier]
                        for name, rows in methods.items()
                    })
                    for tier in ("short", "medium", "long")
                }
        scores["reasoning"] = describe(reasoning)

    for dataset, by_model in questions.items():
        average = average_models(by_model)
        report["origins"][dataset] = describe(average)
        for genre in sorted({row["genre"] for row in average["baseline"]} - {None}):
            report["origins"][genre] = describe({
                name: [row for row in rows if row["genre"] == genre]
                for name, rows in average.items()
            })

    compressors = defaultdict(lambda: defaultdict(list))
    for row in read_jsonl(args.results / "resources/compressors.jsonl"):
        compressors[row["group"]][row["method"]].append(row)
    for title, folder in RESOURCES.items():
        report["resources"][title] = {
            path.stem: summarize(read_jsonl(path), compressors[path.stem])
            for path in sorted((args.results / "resources" / folder).glob("*.jsonl"))
        }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
