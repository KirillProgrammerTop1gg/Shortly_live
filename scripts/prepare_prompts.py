"""Create comparable prompt variants for the evaluation datasets."""

from __future__ import annotations

import argparse
import json
import math
import re
import time
from collections import Counter
from collections.abc import Callable
from enum import Enum
from functools import lru_cache
from itertools import pairwise
from pathlib import Path
from typing import Any

DICTIONARY = (
    "Легенда: CTX = відповідай коротко, використовуючи лише контекст; "
    "UNK = якщо відповіді немає в контексті, поверни UNKNOWN."
)
DICTIONARY_DEFINITIONS = {
    "J": "поверни лише коректний JSON",
    "NA": "не вигадуй дані, яких немає в контексті",
    "EX": "не включай позиції, прямо виключені в умові",
}

WRAPPERS = {
    "uk": {
        "greeting": "Привіт! Будь ласка, допоможи мені, якщо можеш. ",
        "thanks": " Дякую наперед!",
        "squad": "Відповідай коротко, використовуючи лише контекст. "
                 "Якщо відповіді немає, напиши UNKNOWN.",
        "extraction": "Витягни дані з контексту та поверни лише коректний JSON.",
        "reasoning": "Розв'яжи завдання за контекстом і поверни лише коректний JSON.",
        "schema": "Схема",
        "context": "Контекст",
        "squad_task": "Запитання",
        "extraction_task": "Завдання",
        "squad_output": "Відповідь",
        "legend": "Легенда",
        "squad_dictionary": DICTIONARY,
        "definitions": DICTIONARY_DEFINITIONS,
    },
    "en": {
        "greeting": "Hello! Please help me if you can. ",
        "thanks": " Thanks in advance!",
        "squad": "Answer briefly, using only the context. "
                 "If there is no answer, write UNKNOWN.",
        "extraction": "Extract the data from the context and return only valid JSON.",
        "reasoning": "Solve the task using the context and return only valid JSON.",
        "schema": "Schema",
        "context": "Context",
        "squad_task": "Question",
        "extraction_task": "Task",
        "squad_output": "Answer",
        "legend": "Legend",
        "squad_dictionary": (
            "Legend: CTX = answer briefly, using only the context; "
            "UNK = if the context has no answer, return UNKNOWN."
        ),
        "definitions": {
            "J": "return only valid JSON",
            "NA": "do not invent data that is not in the context",
            "EX": "do not include items that the task explicitly excludes",
        },
    },
}
GREETING_PREFIX = WRAPPERS["uk"]["greeting"]
POLITE_SUFFIX = WRAPPERS["uk"]["thanks"]
# Do not end a sentence after common Ukrainian abbreviations such as "571 тис. грн".
SENTENCE_BOUNDARY = re.compile(
    r"(?<=[.!?])(?<!тис\.)(?<!млн\.)(?<!вул\.)(?<!\sм\.)(?<!\sр\.)(\s+)"
)


class CleanupLevel(str, Enum):
    """Aggressiveness levels for rule-based prompt cleanup."""
    CONSERVATIVE = "conservative"   # Remove only greetings/thanks at boundaries
    MODERATE = "moderate"           # Also remove polite requests, hedging
    AGGRESSIVE = "aggressive"       # Also remove filler words, redundancy


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def record_language(record: dict[str, Any]) -> str:
    """Return the record language, detecting Cyrillic when it is not stated."""
    if record.get("language") in WRAPPERS:
        return record["language"]
    text = f"{record['question']} {record['context']}"
    cyrillic = len(re.findall(r"[а-яіїєґ]", text, flags=re.IGNORECASE))
    latin = len(re.findall(r"[a-z]", text, flags=re.IGNORECASE))
    return "uk" if cyrillic >= latin else "en"


def task_instruction(record: dict[str, Any], task_type: str) -> str:
    """Return the instruction; reasoning tasks also answer in JSON but extract nothing."""
    kind = "reasoning" if record.get("task_type") == "reasoning" else task_type
    return WRAPPERS[record_language(record)][kind]


def build_prompt(
    record: dict[str, Any],
    task_type: str,
    include_schema: bool = False,
    context: str | None = None,
) -> str:
    """Build the uncompressed prompt for a record.

    Args:
        record: Dataset record with context, question, etc. A record with its own
            "prompt" is used verbatim unless a replacement context is given.
        task_type: "squad" or "extraction".
        include_schema: Include record["json_schema"] in extraction prompts.
        context: Compressed context that replaces record["context"].

    Returns:
        Formatted prompt string.
    """
    if record.get("prompt"):
        if context is None:
            return record["prompt"]
        return record["prompt"].replace(record["context"], context)

    wrapper = WRAPPERS[record_language(record)]
    instruction = task_instruction(record, task_type)
    if task_type == "extraction" and include_schema and "json_schema" in record:
        schema = json.dumps(record["json_schema"], ensure_ascii=False)
        instruction += f" {wrapper['schema']}: {schema}"
    if record.get("answer_note"):
        instruction += f" {record['answer_note']}"
    output_label = wrapper["squad_output"] if task_type == "squad" else "JSON"
    return (
        f"{wrapper['greeting']}{instruction} "
        f"{wrapper['context']}: {record['context'] if context is None else context}\n"
        f"{wrapper[task_type + '_task']}: {record['question']}{wrapper['thanks']}\n"
        f"{output_label}:"
    )


def build_dictionary_prompt(record: dict[str, Any], task_type: str) -> str:
    """Build the prompt that uses the fixed shared dictionary."""
    wrapper = WRAPPERS[record_language(record)]
    if task_type == "squad":
        return (
            f"{wrapper['greeting']}{wrapper['squad_dictionary']}\nCTX {record['context']}\n"
            f"{wrapper['squad_task']}: {record['question']}{wrapper['thanks']}\n"
            f"{wrapper['squad_output']}:"
        )
    question, codes = compress_dictionary_question(record["question"])
    legend = "; ".join(f"{code} = {wrapper['definitions'][code]}" for code in codes)
    header = f"{wrapper['legend']}: {legend}.\n" if codes else ""
    if "J" not in codes:
        header += task_instruction(record, task_type) + "\n"
    return (
        f"{wrapper['greeting']}{header}"
        f"{wrapper['context']}: {record['context']}\n"
        f"{wrapper['extraction_task']}: {question}{wrapper['thanks']}\nJSON:"
    )


def normalize_whitespace(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def clean_prompt(text: str, level: CleanupLevel = CleanupLevel.MODERATE) -> str:
    """Clean prompt with configurable aggressiveness.

    Args:
        text: The prompt text to clean.
        level: Aggressiveness level (conservative, moderate, aggressive).

    Returns:
        Cleaned prompt text.
    """
    context_start = min(
        (i for w in WRAPPERS.values() if (i := text.find(f"{w['context']}: ")) >= 0),
        default=-1,
    )
    if context_start < 0:
        return normalize_whitespace(text)
    question_candidates = [
        index
        for marker in ("\nЗапитання: ", "\nЗавдання: ", "\nQuestion: ", "\nTask: ")
        if (index := text.find(marker, context_start)) >= 0
    ]
    output_candidates = [
        index
        for marker in ("\nВідповідь:", "\nAnswer:", "\nJSON:")
        if (index := text.find(marker, context_start)) >= 0
    ]
    if not question_candidates or not output_candidates:
        return normalize_whitespace(text)
    question_start = min(question_candidates)
    output_start = min(index for index in output_candidates if index > question_start)
    header = normalize_whitespace(text[:context_start])
    context_and_label = text[context_start:question_start]
    task = text[question_start:output_start]
    output_cue = text[output_start:]

    # Level 1: Conservative - only greetings/thanks at boundaries
    greeting_pattern = (
        r"^(?:(?:привіт|вітаю|доброго дня|доброго ранку|доброго вечора|"
        r"hello|hi|good morning|good afternoon|good evening)"
        r"[!,. ]*\s*)+"
    )
    header = re.sub(greeting_pattern, "", header, flags=re.IGNORECASE)
    signoff_pattern = (
        r"\s+(?:(?:дякую(?: наперед)?|гарного дня|гарного вечора|"
        r"thanks(?: in advance)?|thank you|have a nice day)[!. ]*)+$"
    )
    task = re.sub(signoff_pattern, "", task, flags=re.IGNORECASE)

    if level == CleanupLevel.CONSERVATIVE:
        return f"{header} {context_and_label}{task}{output_cue}"

    # Level 2: Moderate - also remove polite requests
    courtesy_pattern = (
        r"^(?:будь ласка[, ]*)?(?:допоможи(?: мені)?|допоможіть(?: мені)?|"
        r"please help(?: me)?)[^.!?]*[.!?]\s*"
    )
    header = re.sub(courtesy_pattern, "", header, flags=re.IGNORECASE)

    if level == CleanupLevel.MODERATE:
        return f"{header} {context_and_label}{task}{output_cue}"

    # Level 3: Aggressive - remove hedging, filler words
    hedging_patterns = [
        (r"\b(?:я думаю|я вважаю|мабуть|скоріш за все|ймовірно|maybe|perhaps|probably|i think|i believe)\b", ""),
        (r"\b(?:будь ласка|please)\b", ""),
        (r"\s+", " "),
    ]
    for pattern, replacement in hedging_patterns:
        task = re.sub(pattern, replacement, task, flags=re.IGNORECASE)
    task = normalize_whitespace(task)

    return f"{header} {context_and_label}{task}{output_cue}"


def compress_dictionary_question(question: str) -> tuple[str, list[str]]:
    used_codes = []

    def replace_with(code: str):
        def replacement(match: re.Match[str]) -> str:
            used_codes.append(code)
            return code

        return replacement

    compressed = re.sub(
        r"Поверни JSON|Return JSON",
        replace_with("J"),
        question,
        count=1,
        flags=re.IGNORECASE,
    )
    compressed = re.sub(
        r"(?:Не вигадуй|Do not invent)[^.!?]*[.!?]?",
        replace_with("NA"),
        compressed,
        flags=re.IGNORECASE,
    )
    compressed = re.sub(
        r"Не включай|Do not include",
        replace_with("EX"),
        compressed,
        flags=re.IGNORECASE,
    )
    return compressed, list(dict.fromkeys(used_codes))


def terms(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower(), flags=re.UNICODE)


@lru_cache(maxsize=1)
def ukrainian_morphology() -> Any:
    import pymorphy3

    return pymorphy3.MorphAnalyzer(lang="uk")


@lru_cache(maxsize=200_000)
def lemma(word: str) -> str:
    """Return the dictionary form of the most probable reading, such as "проєкт"."""
    return ukrainian_morphology().parse(word)[0].normal_form


def lemmas(text: str) -> list[str]:
    return [lemma(word) for word in terms(text)]


def bm25_score(
    query_terms: list[str],
    document_terms: list[str],
    average_length: float,
    document_frequencies: Counter[str],
    document_count: int,
) -> float:
    frequencies = Counter(document_terms)
    score = 0.0
    for term in set(query_terms):
        frequency = frequencies[term]
        if not frequency:
            continue
        inverse_document_frequency = math.log(
            1 + (document_count - document_frequencies[term] + 0.5)
            / (document_frequencies[term] + 0.5)
        )
        denominator = frequency + 1.2 * (
            1 - 0.75 + 0.75 * len(document_terms) / average_length
        )
        score += inverse_document_frequency * frequency * 2.2 / denominator
    return score


def select_sentences(
    context: str, question: str, budget: int, measure: Callable[[str], int],
    split: Callable[[str], list[str]] = terms,
) -> str:
    """Select the best BM25 sentences within a budget, keeping their original order.

    `split` turns a text into the words that BM25 compares: `terms` or `lemmas`.
    """
    pieces = SENTENCE_BOUNDARY.split(context.strip())
    sentences, separators = pieces[::2], ["", *pieces[1::2]]
    query_terms = split(question)
    sentence_terms = [split(sentence) for sentence in sentences]
    document_frequencies = Counter(
        term for document in sentence_terms for term in set(document)
    )
    average_length = max(1.0, sum(map(len, sentence_terms)) / len(sentence_terms))
    scores = [
        bm25_score(
            query_terms, document, average_length, document_frequencies, len(sentences)
        )
        for document in sentence_terms
    ]
    ranked = sorted(range(len(sentences)), key=lambda index: (-scores[index], index))
    selected = []
    used = 0
    for index in ranked:
        # The separator counts too, so that the joined text stays within budget.
        cost = measure(sentences[index]) + bool(separators[index].count("\n"))
        if used + cost <= budget:
            selected.append(index)
            used += cost
    selected = selected or [ranked[0]]
    text = join_sentences(sentences, separators, selected)
    # Joining can add a token at a boundary, so drop the weakest sentence if needed.
    while len(selected) > 1 and measure(text) > budget:
        selected.pop()
        text = join_sentences(sentences, separators, selected)
    return text


def join_sentences(sentences: list[str], separators: list[str], selected: list[int]) -> str:
    """Join selected sentences in document order, keeping crossed line breaks."""
    order = sorted(selected)
    text = sentences[order[0]]
    for previous, index in pairwise(order):
        crossed = "".join(separators[previous + 1 : index + 1])
        text += ("\n" if "\n" in crossed else " ") + sentences[index]
    return text


def select_context(context: str, question: str, budget: int) -> str:
    """Select context sentences using BM25 with a word budget."""
    return select_sentences(context, question, budget, lambda text: len(text.split()))


def select_context_token_aware(
    context: str, question: str, budget_tokens: int, tokenizer: Any,
    split: Callable[[str], list[str]] = terms,
) -> str:
    """Select context sentences using BM25 with a token budget."""
    return select_sentences(
        context, question, budget_tokens, lambda text: len(tokenizer.encode(text)), split
    )


def prompt_row(
    record: dict[str, Any], task_type: str, method: str, prompt: str, seconds: float = 0.0,
    **extra: Any,
) -> dict[str, Any]:
    """Build one prompt row in the format that the inference runners read."""
    return {
        "id": record["id"],
        "task_type": task_type,
        "method": method,
        "prompt": prompt,
        "compression_seconds": seconds,
        "prompt_word_count": len(terms(prompt)),
        "source_record": record,
        **extra,
    }


def bm25_rows(
    record: dict[str, Any],
    task_type: str,
    budgets: list[int],
    tokenizer: Any,
    include_schema: bool = False,
    method: str = "bm25",
    split: Callable[[str], list[str]] = terms,
) -> list[dict[str, Any]]:
    """Build BM25 rows that keep the given percentages of context tokens."""
    rows = []
    context_tokens = len(tokenizer.encode(record["context"]))
    for percent in budgets:
        started = time.perf_counter()
        context = select_context_token_aware(
            record["context"], record["question"], context_tokens * percent // 100, tokenizer,
            split,
        )
        seconds = time.perf_counter() - started
        used = len(tokenizer.encode(context))
        rows.append(prompt_row(
            record, task_type, f"{method}_{percent}",
            build_prompt(record, task_type, include_schema, context=context),
            seconds,
            context_tokens=context_tokens,
            compressed_context_tokens=used,
            # At least one sentence is kept, which can exceed a very small budget.
            budget_missed=used > context_tokens * percent // 100,
        ))
    return rows


def variants(
    record: dict[str, Any],
    task_type: str,
    bm25_budget: int = 120,
    cleanup_level: CleanupLevel = CleanupLevel.MODERATE,
    include_schema: bool = False,
    budgets: list[int] | None = None,
    tokenizer: Any = None,
) -> list[dict[str, Any]]:
    """Build every non-neural variant of one record.

    With budgets, BM25 keeps those percentages of the context tokens. Without them it
    uses the word budget, for question answering only.
    """
    original = build_prompt(record, task_type, include_schema=include_schema)
    rows = [prompt_row(record, task_type, "baseline", original)]
    for method, compress in (
        ("whitespace", normalize_whitespace),
        ("rule_cleanup", lambda text: clean_prompt(text, level=cleanup_level)),
    ):
        started = time.perf_counter()
        prompt = compress(original)
        rows.append(
            prompt_row(record, task_type, method, prompt, time.perf_counter() - started)
        )
    if budgets:
        rows.extend(bm25_rows(record, task_type, budgets, tokenizer, include_schema))
    elif task_type == "squad":
        started = time.perf_counter()
        context = select_context(record["context"], record["question"], bm25_budget)
        rows.append(prompt_row(
            record, task_type, "bm25", build_prompt(record, task_type, context=context),
            time.perf_counter() - started,
        ))
    if not record.get("prompt"):
        rows.append(prompt_row(
            record, task_type, "dictionary", build_dictionary_prompt(record, task_type)
        ))
    return rows


def load_tokenizer(name: str) -> Any:
    """Load a tiktoken encoding, a local tokenizer directory, or a cached HF tokenizer."""
    if not Path(name).exists() and "/" not in name:
        import tiktoken

        return tiktoken.get_encoding(name)
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(name, local_files_only=True, trust_remote_code=False)


def count_tokens(tokenizer: Any, text: str) -> tuple[int, int | None]:
    """Count raw tokens and, when a chat template exists, templated tokens."""
    raw = len(tokenizer.encode(text))
    if not getattr(tokenizer, "chat_template", None):
        return raw, None
    templated = tokenizer.apply_chat_template(
        [{"role": "user", "content": text}], tokenize=False, add_generation_prompt=True
    )
    return raw, len(tokenizer.encode(templated, add_special_tokens=False))


def write_rows(rows: list[dict[str, Any]], output: Path, tokenizer_name: str | None = None,
               tokenizer: Any = None) -> None:
    """Write prompt rows, adding token counts when a tokenizer is available."""
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        for row in rows:
            raw, chat = count_tokens(tokenizer, row["prompt"]) if tokenizer else (None, None)
            handle.write(json.dumps({
                **row,
                "prompt_token_count": raw,
                "prompt_chat_token_count": chat,
                "tokenizer": tokenizer_name,
            }, ensure_ascii=False) + "\n")
    print(f"Wrote {len(rows)} prompt variants to {output}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--type", choices=("squad", "extraction"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--bm25-budget", type=int, default=120, help="BM25 word budget without --budgets."
    )
    parser.add_argument(
        "--budgets", type=int, nargs="+",
        help="Percentages of context tokens for BM25 to keep (requires --tokenizer-model).",
    )
    parser.add_argument(
        "--lemmas", action="store_true",
        help="Write only BM25 rows that compare Ukrainian dictionary forms (requires --budgets).",
    )
    parser.add_argument(
        "--cleanup-level",
        choices=[c.value for c in CleanupLevel],
        default=CleanupLevel.MODERATE.value,
        help="Rule cleanup aggressiveness: conservative, moderate, aggressive",
    )
    parser.add_argument(
        "--include-schema",
        action="store_true",
        help="Include JSON schema in extraction prompts (requires json_schema field in records)",
    )
    parser.add_argument(
        "--tokenizer-model",
        help="Local tokenizer directory, cached HF model ID, or tiktoken encoding name.",
    )
    args = parser.parse_args()
    if args.bm25_budget < 1:
        parser.error("--bm25-budget must be positive")
    if args.budgets and not args.tokenizer_model:
        parser.error("--budgets requires --tokenizer-model")
    if args.lemmas and not args.budgets:
        parser.error("--lemmas requires --budgets")
    if args.budgets and not all(0 < percent < 100 for percent in args.budgets):
        parser.error("--budgets must be between 1 and 99")

    tokenizer = load_tokenizer(args.tokenizer_model) if args.tokenizer_model else None
    if args.lemmas:
        ukrainian_morphology()  # Loading it must not count as compression time.
        rows = [
            row for record in read_jsonl(args.dataset) if record_language(record) == "uk"
            for row in bm25_rows(record, args.type, args.budgets, tokenizer,
                                 args.include_schema, "bm25_lemma", lemmas)
        ]
        write_rows(rows, args.output, args.tokenizer_model, tokenizer)
        return
    rows = [
        row
        for record in read_jsonl(args.dataset)
        for row in variants(
            record,
            args.type,
            args.bm25_budget,
            cleanup_level=CleanupLevel(args.cleanup_level),
            include_schema=args.include_schema,
            budgets=args.budgets,
            tokenizer=tokenizer,
        )
    ]
    write_rows(rows, args.output, args.tokenizer_model, tokenizer)


if __name__ == "__main__":
    main()
