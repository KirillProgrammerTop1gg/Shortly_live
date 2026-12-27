"""Compress Ukrainian prompts by translating them into English.

Names, quoted titles and Latin identifiers stay unchanged, and every translated
sentence is checked to contain the same numbers, so references stay comparable.
"""

from __future__ import annotations

import argparse
import json
import re
import time
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any

from prepare_prompts import (
    SENTENCE_BOUNDARY,
    bm25_rows,
    build_prompt,
    load_tokenizer,
    prompt_row,
    read_jsonl,
    record_language,
    write_rows,
)

Translate = Callable[[list[str]], list[str]]
ANSWER_NOTES = {
    "squad": "Give the answer in Ukrainian.",
    "extraction": "Write text values in Ukrainian.",
}
CAPITALIZED = r"[А-ЯІЇЄҐ][\w'’ʼ-]*"
OPERAND = r"\(*(?:[A-Za-z]\w*|\d+)\)*"
FORMULA = rf"{OPERAND}(?:\s*#\s*{OPERAND})+|#"  # OPUS-MT silently drops this symbol
PROTECTED = re.compile(
    rf"{FORMULA}|"
    r"«[^»]*»"                                  # quoted titles
    rf"|{CAPITALIZED}(?:\s+{CAPITALIZED})+"      # full names
    rf"|(?<=[^\s.!?]\s){CAPITALIZED}"            # capitalized words inside a sentence
    r"|[A-Za-z_][\w./@-]*\w|[A-Za-z]"            # Latin words, codes, field names
)
PLACEHOLDER = "X{}X"
# OPUS-MT breaks on these forms, so they are rewritten with the same meaning first.
NORMALIZATIONS = (
    (re.compile(r"\s+[—–]\s+"), " - "),
    (re.compile(r"тис\.\s*грн"), "тисяч гривень"),
    (re.compile(r"млн\.?\s*грн"), "мільйонів гривень"),
    (re.compile(r"(?<=\d)\s*рр\.?(?!\w)"), " років"),
    (re.compile(r"(?<=\d)\s*р\.?(?!\w)"), " року"),
    (re.compile(r"(?<=\d)\s*год\.?(?!\w)"), " годин"),  # was read as "years"
    (re.compile(r"(?<=\d)\s*хв\.?(?!\w)"), " хвилин"),
    (re.compile(r"JSON-об['’ʼ]єкт"), "об'єкт JSON"),
    (re.compile(r"JSON-масив"), "масив JSON"),
)
NUMBER = re.compile(r"\d+(?:[.,:]\d+)*")
CODE_BLOCK = re.compile(r"(\n```.*?\n```)", re.DOTALL)


def numbers(text: str) -> Counter[str]:
    return Counter(NUMBER.findall(text))


def digits(text: str) -> Counter[str]:
    return Counter(re.findall(r"\d", text))


def normalize(text: str) -> str:
    for pattern, replacement in NORMALIZATIONS:
        text = pattern.sub(replacement, text)
    return text


def protect(sentence: str) -> tuple[str, list[str]]:
    """Replace protected spans with placeholders."""
    spans: list[str] = []

    def replace(match: re.Match[str]) -> str:
        spans.append(match.group())
        return PLACEHOLDER.format(len(spans))

    return PROTECTED.sub(replace, sentence), spans


def restore(translated: str, spans: list[str]) -> str | None:
    """Put protected spans back, or return None if a placeholder was damaged."""
    for index in range(len(spans), 0, -1):
        placeholder = PLACEHOLDER.format(index)
        if translated.count(placeholder) != 1:
            return None
        translated = translated.replace(placeholder, spans[index - 1])
    return translated


def translate_text(
    text: str, translate: Translate, keep_names: bool = True
) -> tuple[str, dict[str, int]]:
    """Translate text sentence by sentence without changing names or numbers.

    With keep_names=False names are translated too, and only numbers are checked.

    Sentences with a damaged name or number are translated again piece by piece
    between the protected spans, which always preserves them. Code blocks are not text
    and stay as they are.
    """
    blocks = CODE_BLOCK.split(text)
    if len(blocks) > 1:
        stats: Counter[str] = Counter()
        for index in range(0, len(blocks), 2):
            if blocks[index].strip():
                blocks[index], part = translate_text(blocks[index], translate, keep_names)
                stats.update(part)
        return "".join(blocks), dict(stats)
    pieces = SENTENCE_BOUNDARY.split(normalize(text))
    sentences = pieces[::2]
    masked = [
        protect(sentence) if keep_names else (sentence, []) for sentence in sentences
    ]
    translated = translate([sentence for sentence, _ in masked])
    stitched = 0
    for index, (_, spans) in enumerate(masked):
        result = restore(translated[index], spans)
        if keep_names:
            damaged = result is None or numbers(result) != numbers(sentences[index])
        else:  # A full translation may write 48,8 as 48.8 and 10 000 as 10,000.
            damaged = digits(result) != digits(sentences[index])
        if damaged:
            result = translate_pieces(sentences[index], translate, keep_names)
            stitched += 1
        pieces[2 * index] = result
    return "".join(pieces), {"sentences": len(sentences), "stitched_sentences": stitched}


def translate_pieces(sentence: str, translate: Translate, keep_names: bool = True) -> str:
    """Translate only the text between numbers and, unless disabled, names."""
    fixed = re.compile(f"({PROTECTED.pattern}|{NUMBER.pattern})" if keep_names
                       else f"({NUMBER.pattern})")
    parts = fixed.split(sentence)
    indexes = [i for i in range(0, len(parts), 2) if re.search(r"[^\W\d_]", parts[i])]
    results = translate([parts[i].strip() for i in indexes])
    for i, result in zip(indexes, results, strict=True):
        if NUMBER.search(result) or not result.strip():
            result = parts[i].strip()
        left = parts[i][: len(parts[i]) - len(parts[i].lstrip())]
        right = parts[i][len(parts[i].rstrip()):]
        ends_sentence = parts[i].rstrip()[-1:] in ".!?,;:"
        body = result.strip() if ends_sentence else result.strip().rstrip(".")
        parts[i] = left + body + right
    return "".join(parts)


class DictionaryTranslator:
    """Word-by-word translation through lemmas, without a neural network."""

    name = "dictionary"

    def __init__(self, path: Path) -> None:
        import pymorphy3

        self.entries: dict[str, str] = json.loads(path.read_text(encoding="utf-8"))
        self.morphology = pymorphy3.MorphAnalyzer(lang="uk")
        self.cache: dict[str, str] = {}

    def word(self, word: str) -> str:
        key = word.lower().replace("’", "'").replace("ʼ", "'")
        if key not in self.cache:
            candidates = [key, *(p.normal_form for p in self.morphology.parse(key))]
            self.cache[key] = next(
                (self.entries[c] for c in candidates if c in self.entries), word
            )
        return self.cache[key]

    def __call__(self, sentences: list[str]) -> list[str]:
        return [
            re.sub(r"[А-Яа-яІіЇїЄєҐґ][А-Яа-яІіЇїЄєҐґ'’ʼ-]*", lambda m: self.word(m.group()), text)
            for text in sentences
        ]


class MarianTranslator:
    """Neural translator: OPUS-MT, or NLLB, which needs explicit language codes."""

    def __init__(self, path: str, device: str, batch_size: int = 16) -> None:
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

        self.name = Path(path).name
        self.model = AutoModelForSeq2SeqLM.from_pretrained(path, local_files_only=True)
        self.model.to(device).eval()
        self.options: dict[str, Any] = {}
        languages = {}
        if self.model.config.model_type == "m2m_100":
            languages = {"src_lang": "ukr_Cyrl"}
        self.tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True, **languages)
        if languages:
            self.options["forced_bos_token_id"] = self.tokenizer.convert_tokens_to_ids("eng_Latn")
            if device != "cpu":
                self.model.half()
        self.model.generation_config.max_length = None
        self.batch_size = batch_size

    def __call__(self, sentences: list[str]) -> list[str]:
        import torch

        # Similar lengths in one batch waste less padding.
        order = sorted(range(len(sentences)), key=lambda i: len(sentences[i]))
        results = [""] * len(sentences)
        for start in range(0, len(order), self.batch_size):
            batch = order[start : start + self.batch_size]
            encoded = self.tokenizer(
                [sentences[i] for i in batch], return_tensors="pt", padding=True,
                truncation=True, max_length=512,
            ).to(self.model.device)
            with torch.inference_mode():
                output = self.model.generate(
                    **encoded, max_new_tokens=256, num_beams=1, do_sample=False,
                    **self.options,
                )
            decoded = self.tokenizer.batch_decode(output, skip_special_tokens=True)
            for i, text in zip(batch, decoded, strict=True):
                results[i] = text
        return results


def translated_record(record: dict[str, Any], context: str, question: str,
                      task_type: str) -> dict[str, Any]:
    """Build the English record that the prompt is assembled from."""
    english = {**record, "context": context, "question": question, "language": "en"}
    if record.get("task_type") != "reasoning":  # Its answers do not depend on the language.
        english["answer_note"] = ANSWER_NOTES[task_type]
    return english


def translated_rows(
    record: dict[str, Any], task_type: str, method: str, context: str, question: str,
    budgets: list[int] | None = None, tokenizer: Any = None,
    extra: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Build the prompts of one translation.

    Questions are asked twice, for an answer in Ukrainian and, as "<method>_en", in
    English, because writing Ukrainian after an English text costs quality.
    """
    english = translated_record(record, context, question, task_type)
    variants = [(method, english)]
    if task_type == "squad":
        without_note = {k: v for k, v in english.items() if k != "answer_note"}
        variants.append((f"{method}_en", without_note))
    rows = [
        prompt_row(record, task_type, name, build_prompt(variant, task_type), **(extra or {}))
        for name, variant in variants
    ]
    if budgets:
        name, variant = variants[-1]
        for row in bm25_rows(variant, task_type, budgets, tokenizer, method=f"{name}+bm25"):
            rows.append({**row, **(extra or {}), "source_record": record})
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--type", choices=("squad", "extraction"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tokenizer-model", required=True, help="Answering model tokenizer.")
    parser.add_argument("--dictionary", type=Path, help="Word dictionary JSON.")
    parser.add_argument("--mt-model", help="Local OPUS-MT directory.")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int)
    parser.add_argument("--budgets", type=int, nargs="+", default=[50],
                        help="BM25 percentages to apply after neural translation.")
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if args.threads:
        import torch

        torch.set_num_threads(args.threads)

    translators: dict[str, Any] = {}
    if args.dictionary:
        translators["translate_dict"] = DictionaryTranslator(args.dictionary)
    if args.mt_model:
        translators["translate_mt"] = MarianTranslator(args.mt_model, args.device)

    tokenizer = load_tokenizer(args.tokenizer_model)
    records = [
        record for record in read_jsonl(args.dataset)
        if record_language(record) == "uk" and not record.get("prompt")
    ][: args.limit]
    for translator in translators.values():
        translator(["Перевірка."])  # Load and warm up outside the timed region.

    rows = []
    for record in records:
        if ideal := record.get("ideal_translation"):
            rows += translated_rows(
                record, args.type, "translate_ideal", ideal["context"], ideal["question"]
            )
        for method, translator in translators.items():
            # Extraction must return Ukrainian names exactly, so they stay in the text.
            keep_names = method == "translate_dict" or args.type == "extraction"
            started = time.perf_counter()
            context, stats = translate_text(record["context"], translator, keep_names)
            question, _ = translate_text(record["question"], translator, keep_names)
            extra = {
                "compressor_seconds": time.perf_counter() - started,
                "compressor_model": translator.name,
                "compressor_device": args.device if method == "translate_mt" else "cpu",
                "translation_stats": stats,
            }
            budgets = args.budgets if method == "translate_mt" else []
            rows += translated_rows(
                record, args.type, method, context, question, budgets, tokenizer, extra
            )
    write_rows(rows, args.output, args.tokenizer_model, tokenizer)


if __name__ == "__main__":
    main()
