"""Check the router: does it recognise tasks and texts, and what do its choices give.

The answers are those of the finished runs: for every example the score and the tokens of
the method that the router chose are looked up, so no model has to answer again. The table
inside the router comes from the same runs, so this shows what the recommendations give
together; it is not an independent proof of them.
"""

from __future__ import annotations

import argparse
import json
import re
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from build_report import MODELS as RUNS
from build_report import QUESTIONS, REASONING, load_rows
from prepare_prompts import read_jsonl
from prompt_router import MODELS, choose, classifier, text_kind
from summarize_runs import compare_with_baseline

TASK_OF = {**dict.fromkeys(QUESTIONS, "fact"), **dict.fromkeys(REASONING, "reasoning"),
           **dict.fromkeys(("long-extraction", "constraint-extraction", "decision-rules"),
                           "conditions")}
# The answer format of our tasks names "reasoning" outright, which would be a hint.
FORMAT = re.compile(r"\s*Поверни лише JSON-об['’]єкт із двома полями.*", re.DOTALL)
QUESTION_METHODS = {"none": "baseline", "bm25": "bm25_lemma_50", "translate": "translate_mt_en",
                    "translate+bm25": "translate_mt_en+bm25_50"}


def expected_text(dataset: str, record: dict) -> str | None:
    if dataset == "long-qa":
        return "uniform"
    if dataset == "native-qa" or record["length_tier"] == "short":
        return "coherent"
    return "mixed"


def run_method(dataset: str, method: str) -> str:
    if dataset in QUESTIONS:
        return QUESTION_METHODS[method]
    return {"none": "baseline", "translate": "translate_mt"}.get(method, QUESTION_METHODS[method])


def summary(rows: list[dict], base: list[dict]) -> dict:
    low, high = compare_with_baseline(rows, base, "score")["score_diff_ci95"]
    return {"n": len(rows), "score": 100 * sum(r["score"] for r in rows) / len(rows),
            "ci": [100 * low, 100 * high],
            "input_percent": 100 * sum(r["input"] for r in rows) / sum(r["input"] for r in base)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--data", type=Path, default=Path("data/processed"))
    parser.add_argument("--handwritten", type=Path, default=Path("data/router/handwritten.jsonl"))
    parser.add_argument("--classifier", choices=("rules", "llm", "jev"), default="rules")
    parser.add_argument("--llm-url")
    parser.add_argument("--output", type=Path, default=Path("reports/router.json"))
    parser.add_argument("--name", help="Name of this classifier in the output.")
    args = parser.parse_args()
    classify = classifier(args.classifier, args.llm_url)

    tasks, texts, kinds, seconds = defaultdict(Counter), defaultdict(Counter), {}, []
    for dataset in TASK_OF:
        records = [r for r in read_jsonl(args.data / f"{dataset}.jsonl")
                   if r["language"] == "uk" and r["split"] == "test" and not r.get("ambiguous")]
        with ThreadPoolExecutor(1 if args.classifier == "rules" else 4) as pool:
            found = pool.map(
                lambda r: classify(r["context"], FORMAT.sub("", r["question"])), records)
            for record, task in zip(records, found, strict=True):
                text = text_kind(record["context"])
                kinds[dataset, record["id"]] = task, text
                tasks[dataset][task] += 1
                if dataset in QUESTIONS:
                    texts[f"{dataset}/{expected_text(dataset, record)}"][text] += 1
    mistakes = []
    handwritten = read_jsonl(args.handwritten)
    for record in handwritten:
        started = time.perf_counter()
        task = classify(record["context"], record["question"])
        seconds.append(time.perf_counter() - started)
        if task != record["task"]:
            mistakes.append({"id": record["id"], "question": record["question"], "got": task})

    outcomes = {}
    for title, model in RUNS.items():
        chosen, base, fixed, used = [], [], defaultdict(list), Counter()
        for dataset in TASK_OF:
            methods = load_rows(args.results, args.data, dataset, model)
            by_method = {name: {r["id"]: r for r in rows} for name, rows in methods.items()}
            for row in methods["baseline"]:
                method, _ = choose(*kinds[dataset, row["id"]], MODELS[title])
                used[method] += 1
                name = run_method(dataset, method)
                if name not in by_method:  # lemmas were not run on lists and decisions
                    name = "bm25_50"
                chosen.append(by_method[name][row["id"]])
                base.append(row)
                plain = {"BM25": "bm25_50", "LLMLingua-2": "llmlingua2_50",
                         "translation": "translate_mt_en" if dataset in QUESTIONS
                         else "translate_mt"}
                for label, fixed_name in plain.items():
                    fixed[label].append(by_method[fixed_name][row["id"]])
        outcomes[title] = {
            "none": summary(base, base), "router": summary(chosen, base),
            **{f"always {label}": summary(rows, base) for label, rows in fixed.items()},
            "methods": dict(used)}

    report = json.loads(args.output.read_text()) if args.output.exists() else {}
    report[args.name or args.classifier] = {
        "tasks": tasks, "texts": texts, "handwritten": {
            "n": len(handwritten), "correct": len(handwritten) - len(mistakes),
            "mistakes": mistakes},
        "median_classify_seconds": sorted(seconds)[len(seconds) // 2], "outcomes": outcomes}
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(report[args.name or args.classifier], ensure_ascii=False, indent=1)[:12000])


if __name__ == "__main__":
    main()
