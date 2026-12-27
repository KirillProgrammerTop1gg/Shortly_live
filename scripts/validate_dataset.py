"""Validate the project's JSONL evaluation datasets."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    records = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        try:
            record = json.loads(line)
        except json.JSONDecodeError as error:
            raise ValueError(f"{path}:{line_number}: invalid JSON: {error.msg}") from error
        if not isinstance(record, dict):
            raise ValueError(f"{path}:{line_number}: each record must be a JSON object")
        records.append(record)
    return records


def validate_prompt(record: dict[str, Any], location: str) -> None:
    """Check that a natural prompt contains its context, which compressors replace."""
    if record.get("prompt") and record["prompt"].count(record["context"]) != 1:
        raise ValueError(f"{location}: prompt must contain the context exactly once")


def validate_squad(records: list[dict[str, Any]], path: Path) -> None:
    required = {"id", "context", "question", "answers", "is_unanswerable"}
    ids = set()
    for index, record in enumerate(records, 1):
        missing = required - record.keys()
        if missing:
            raise ValueError(f"{path}:{index}: missing fields {sorted(missing)}")
        if record["id"] in ids:
            raise ValueError(f"{path}:{index}: duplicate id {record['id']}")
        ids.add(record["id"])
        validate_prompt(record, f"{path}:{index}")
        if not isinstance(record["answers"], list):
            raise ValueError(f"{path}:{index}: answers must be a list")
        if record["is_unanswerable"] != (len(record["answers"]) == 0):
            raise ValueError(f"{path}:{index}: answer flag conflicts with references")
        # Inflected answers may differ from the text, so a quotation can stand in for them.
        quotes = [record["evidence"]] if record.get("evidence") else record["answers"]
        if record["answers"] and not any(
            quote.casefold() in record["context"].casefold() for quote in quotes
        ):
            raise ValueError(f"{path}:{index}: no reference answer occurs in context")


def validate_extraction(records: list[dict[str, Any]], path: Path) -> None:
    required = {"id", "task_type", "context", "question", "expected", "constraints"}
    ids = set()
    for index, record in enumerate(records, 1):
        missing = required - record.keys()
        if missing:
            raise ValueError(f"{path}:{index}: missing fields {sorted(missing)}")
        if record["id"] in ids:
            raise ValueError(f"{path}:{index}: duplicate id {record['id']}")
        ids.add(record["id"])
        validate_prompt(record, f"{path}:{index}")
        if record["task_type"] not in ("structured_extraction", "reasoning"):
            raise ValueError(f"{path}:{index}: unexpected task_type")
        if not isinstance(record["expected"], dict):
            raise ValueError(f"{path}:{index}: expected must be a JSON object")
        if not isinstance(record["constraints"], list) or not record["constraints"]:
            raise ValueError(f"{path}:{index}: constraints must be a non-empty list")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "dataset",
        type=Path,
        nargs="?",
        default=Path("data/processed/structured-extraction.jsonl"),
    )
    parser.add_argument(
        "--type", choices=("squad", "extraction"), default="extraction"
    )
    args = parser.parse_args()
    records = read_jsonl(args.dataset)
    validator = validate_squad if args.type == "squad" else validate_extraction
    validator(records, args.dataset)
    print(f"Valid: {len(records)} records in {args.dataset}")


if __name__ == "__main__":
    main()
