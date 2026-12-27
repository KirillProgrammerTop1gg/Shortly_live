"""Judge question-answering predictions by meaning with a local GGUF model.

Token overlap rejects correct answers in other words, such as "Britain" for "The UK". The
judge sees only the question, the references and the answer, never the method or the
answering model. Obvious cases are decided by rules, and equal answers are judged once.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import socket
import tempfile
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path
from typing import Any

from run_common import read_jsonl
from run_llamacpp import request_json, require_gpu_device, server_environment, start_server
from score_predictions import canonical_answer, exact_match, squad_references, with_english_answers

ANSWERABLE = """You grade answers to reading questions. Answers and references may be in \
Ukrainian, English or a mix of both.

Each reference below is a complete correct answer on its own. The answer is CORRECT if its \
reply to the question means the same as any one of them, even if it does not mention the \
others. A full sentence, a long explanation, a list with more items or extra details that no \
reference mentions do not make it INCORRECT. It is INCORRECT if its reply to the question is \
something else, contradicts every reference, is too vague to tell, or says that there is no \
answer.

Ignore differences in language, grammar, word order, spelling, transliteration of names, \
units format. Do not use your own knowledge to correct the references.

Question: {question}
{references}
Answer to grade: {answer}

First write at most 15 words: which reference, if any, does the answer match? Then write on \
a new line: VERDICT: CORRECT or VERDICT: INCORRECT."""
UNANSWERABLE = """You grade answers to reading questions. Answers and references may be in \
Ukrainian, English or a mix of both.

The text does not contain an answer to this question. The answer is CORRECT only if it says \
that the answer is unknown, missing or not given in the text. It is INCORRECT if it states \
any specific answer.

Question: {question}
Answer to grade: {answer}

Reply with one word: CORRECT or INCORRECT."""
VERDICT = re.compile(r"(?:^|VERDICT:)\W*(INCORRECT|CORRECT)\b")


@lru_cache(maxsize=1)
def ukrainian_morphology() -> Any:
    import pymorphy3

    return pymorphy3.MorphAnalyzer(lang="uk")


@lru_cache(maxsize=100_000)
def dictionary_forms(word: str) -> frozenset[str]:
    return frozenset(form.normal_form for form in ukrainian_morphology().parse(word))


def differs_only_in_case(answer: str, reference: str) -> bool:
    """Accept "у Полтаві" for "Полтава", because we score content and not the word form.

    Some questions ask for the nominative, and the judge model rejected other cases there
    inconsistently, which looked like an effect of the compression method.

    Only a reference word in its dictionary form can match, so "Сума" is not "Суми".
    """
    given, expected = (re.findall(r"[\w'’-]+", text.lower()) for text in (answer, reference))
    if len(given) == len(expected) + 1 and given[0] in {"у", "в"}:
        given = given[1:]
    return bool(given) and len(given) == len(expected) and all(
        word == target or target in dictionary_forms(word)
        for word, target in zip(given, expected, strict=True)
    )


def rule_verdict(record: dict[str, Any], prediction: Any) -> bool | None:
    """Decide exact matches, case forms and UNKNOWN without the judge, or return None."""
    answer = canonical_answer(prediction)
    if prediction is None or not answer.strip():
        return False
    if exact_match(answer, squad_references(record)):
        return True
    if record["answers"] and answer == "UNKNOWN":
        return False
    if any(differs_only_in_case(answer, text) for text in record["answers"]):
        return True
    return None


def judge_prompt(record: dict[str, Any], prediction: Any) -> str:
    template = ANSWERABLE if record["answers"] else UNANSWERABLE
    references = "\n".join(
        f"Reference {number}: {text}"
        for number, text in enumerate(squad_references(record), 1)
    )
    return template.format(
        question=record["question"], references=references,
        answer=" ".join(str(prediction).split()),
    )


def parse_verdict(reply: str) -> bool | None:
    """Read the verdict; the judge often adds an explanation before or after it."""
    found = VERDICT.search(reply.strip())
    return found.group(1) == "CORRECT" if found else None


def judgement_key(record: dict[str, Any], prediction: Any) -> str:
    return hashlib.sha256(judge_prompt(record, prediction).encode()).hexdigest()[:20]


def pending_prompts(
    records: dict[str, dict[str, Any]], runs: Iterable[dict[str, Any]], done: set[str]
) -> dict[str, tuple[str, dict[str, Any]]]:
    """Return unjudged prompts by key, each one once."""
    pending = {}
    for run in runs:
        record = records.get(run["id"])
        if record is None or rule_verdict(record, run["prediction"]) is not None:
            continue
        key = judgement_key(record, run["prediction"])
        if key not in done:
            pending[key] = (judge_prompt(record, run["prediction"]), {
                "question": record["question"],
                "references": squad_references(record) if record["answers"] else [],
                "answer": run["prediction"],
            })
    return pending


def judge_all(
    pending: dict[str, tuple[str, dict[str, Any]]], ask: Callable[[str], str], output: Path,
    workers: int = 4,
) -> int:
    """Judge every prompt and append the verdicts, so an interrupted run can continue."""
    keys = list(pending)
    random.Random(42).shuffle(keys)
    invalid = 0
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("a", encoding="utf-8") as stream, ThreadPoolExecutor(workers) as pool:
        for key, reply in zip(keys, pool.map(lambda k: ask(pending[k][0]), keys), strict=True):
            correct = parse_verdict(reply)
            if correct is None:
                invalid += 1
                print(f"No verdict in: {reply!r}")
                continue
            row = {"key": key, "correct": correct, **pending[key][1], "reply": reply.strip()}
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
            stream.flush()
    return invalid


def load_judgements(path: Path) -> dict[str, bool]:
    return {row["key"]: row["correct"] for row in read_jsonl(path)} if path.exists() else {}


def verdict(record: dict[str, Any], prediction: Any, judgements: dict[str, bool]) -> float | None:
    """Return 1.0, 0.0, or None if the judge has not seen this answer."""
    decided = rule_verdict(record, prediction)
    if decided is None:
        decided = judgements.get(judgement_key(record, prediction))
    return None if decided is None else float(decided)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--runs", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--server", type=Path, required=True, help="Path to llama-server.")
    parser.add_argument("--model", type=Path, required=True, help="GGUF file (first shard).")
    parser.add_argument("--gpu-layers", type=int, default=99)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()

    records = with_english_answers(read_jsonl(args.dataset))
    pending = pending_prompts(
        records, (row for path in args.runs for row in read_jsonl(path)),
        set(load_judgements(args.output)),
    )
    if args.limit:
        pending = dict(list(pending.items())[: args.limit])
    print(f"{len(pending)} answers to judge", flush=True)
    if not pending:
        return
    environment = server_environment(args.server)
    require_gpu_device(args.server, environment)
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    command = [
        str(args.server), "--model", str(args.model), "--host", "127.0.0.1", "--port", str(port),
        "--ctx-size", "6144", "--parallel", "4", "--n-gpu-layers", str(args.gpu_layers),
    ]

    def send(messages: list[dict[str, str]], **options: Any) -> str:
        reply = request_json(f"{url}/v1/chat/completions", {
            "messages": messages, "temperature": 0, "seed": 42, **options,
        })
        return reply["choices"][0]["message"]["content"]

    def ask(prompt: str) -> str:
        messages = [{"role": "user", "content": prompt}]
        reply = send(messages, max_tokens=120)
        if parse_verdict(reply) is None:
            # A misspelled or undecided verdict: ask again and allow only the two words.
            word = send([
                *messages, {"role": "assistant", "content": reply},
                {"role": "user", "content": "Reply with one word: CORRECT or INCORRECT."},
            ], max_tokens=6, grammar='root ::= "CORRECT" | "INCORRECT"')
            reply = f"{reply.strip()}\nVERDICT: {word}"
        return reply

    with tempfile.NamedTemporaryFile("w", suffix="-judge.log", delete=False) as log:
        process = start_server(command, environment, url, log)
        try:
            invalid = judge_all(pending, ask, args.output)
        finally:
            process.terminate()
            process.wait(timeout=30)
    print(f"Judged {len(pending) - invalid} answers, {invalid} invalid replies")


if __name__ == "__main__":
    main()
