"""Build native-qa.jsonl: questions about texts first written in Ukrainian.

`data/native-qa/cases.json` keeps every text with its question, accepted answers, a quote that
proves the answer, and the source with its licence. The script checks the cases and writes them in
the format of the other question sets. With `--control-from` it also writes prompts that ask the
same questions without the text, to see what a model remembers from training.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

from run_common import read_jsonl

TIERS = ((330, "short"), (650, "medium"))
CONTROL = "no_context"
FIELDS = ("author", "title", "url", "revision", "licence")


def tier(text: str) -> str:
    words = len(text.split())
    return next((name for limit, name in TIERS if words <= limit), "long")


def build_record(case: dict[str, Any]) -> dict[str, Any]:
    """Check one case and turn it into a dataset record."""
    text, answers, quote = case["text"].strip(), case["answers"], case["evidence"]
    required = {"question": case["question"], **{f: case["source"].get(f) for f in FIELDS}}
    if missing := [name for name, value in required.items() if not str(value or "").strip()]:
        raise ValueError(f"{case['id']}: empty {missing}")
    if bool(answers) != bool(case["answers_en"]):
        raise ValueError(f"{case['id']}: answers are needed in both languages")
    if bool(answers) != bool(quote) or quote not in text:
        raise ValueError(f"{case['id']}: the quote must be in the text, and only with an answer")
    middle = (text.find(quote) + len(quote) / 2) / len(text)
    return {
        "id": f"native-{case['id']}-uk", "pair_id": f"native-{case['id']}",
        "case_type": "answerable" if answers else "unanswerable", "genre": case["genre"],
        "length_tier": tier(text), "split": "test", "context": text,
        "question": case["question"], "answers": answers,
        "answers_en": case["answers_en"], "is_unanswerable": not answers,
        "evidence": quote, "source": case["source"], "language": "uk",
        "position": ("none" if not answers else
                     "start" if middle < 1 / 3 else "middle" if middle < 2 / 3 else "end"),
    }


def control_prompt(row: dict[str, Any], question: str) -> dict[str, Any]:
    prompt = ("Відповідай коротко. Якщо не знаєш відповіді, напиши UNKNOWN.\n"
              f"Запитання: {question}\nВідповідь:")
    kept = {k: v for k, v in row.items() if not k.startswith("prompt_") and k != "tokenizer"}
    return {**kept, "method": CONTROL, "prompt": prompt, "compression_seconds": 0.0,
            "prompt_word_count": len(prompt.split())}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=Path, default=Path("data/native-qa/cases.json"))
    parser.add_argument("--output", type=Path, default=Path("data/processed/native-qa.jsonl"))
    parser.add_argument("--control-from", type=Path, help="Prompt file with baseline rows.")
    parser.add_argument("--control-output", type=Path)
    args = parser.parse_args()
    records = [build_record(c) for c in json.loads(args.cases.read_text(encoding="utf-8"))]
    if len({r["id"] for r in records}) != len(records) or len(
            {r["context"] for r in records}) != len(records):
        raise ValueError("Repeated id or text")
    if args.control_from:
        questions = {r["id"]: r["question"] for r in records}
        rows = [control_prompt(row, questions[row["id"]])
                for row in read_jsonl(args.control_from) if row["method"] == "baseline"]
        output = args.control_output or args.control_from.with_name("control.jsonl")
    else:
        rows, output = records, args.output
        print(Counter((r["genre"], r["case_type"]) for r in records))
    with output.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"Wrote {len(rows)} rows to {output}")


if __name__ == "__main__":
    main()
