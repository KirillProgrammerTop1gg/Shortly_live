"""Compress contexts with LLMLingua-2 to given percentages of answering-model tokens."""

from __future__ import annotations

import argparse
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from prepare_prompts import (
    build_prompt,
    load_tokenizer,
    prompt_row,
    read_jsonl,
    write_rows,
)

MODEL_NAME = "microsoft/llmlingua-2-xlm-roberta-large-meetingbank"


def compress_to_budget(
    compress: Any, context: str, budget: int, measure: Any, percent: int, attempts: int = 5
) -> tuple[str, float, int]:
    """Lower the LLMLingua rate until the result fits the answering-model budget.

    LLMLingua counts its own tokens, so its rate only approximates the budget. Digits
    and punctuation are always kept, so very short texts may not reach it; the shortest
    result is then returned. Returns the text, the seconds of its call, and its number.
    """
    rate = percent / 100
    results = []
    for attempt in range(1, attempts + 1):
        started = time.perf_counter()
        text = compress(context, rate)
        used = measure(text)
        results.append((used, attempt, text, time.perf_counter() - started))
        if used <= budget:
            break
        rate *= 0.97 * budget / used
    _, attempt, text, seconds = min(results)
    return text, seconds, attempt


def load_compressor(model: str, device: str) -> Callable[[str, float], str]:
    """Load LLMLingua-2 and return its compression function, already warmed up."""
    from llmlingua import PromptCompressor

    compressor = PromptCompressor(model, use_llmlingua2=True, device_map=device)
    # The library picks word-boundary rules by the published name, not the local path.
    compressor.model_name = MODEL_NAME

    def compress(context: str, rate: float) -> str:
        return compressor.compress_prompt(
            [context], rate=rate, force_tokens=["\n", ".", "?", "!"], force_reserve_digit=True
        )["compressed_prompt"]

    compress("Warm up the model before timing.", 0.5)
    return compress


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--type", choices=("squad", "extraction"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", default="models/llmlingua-2")
    parser.add_argument("--tokenizer-model", required=True, help="Answering model tokenizer.")
    parser.add_argument("--budgets", type=int, nargs="+", default=[75, 50, 25])
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()

    compress = load_compressor(args.model, args.device)
    tokenizer = load_tokenizer(args.tokenizer_model)
    rows = []
    for record in read_jsonl(args.dataset)[: args.limit]:
        total = len(tokenizer.encode(record["context"]))
        for percent in args.budgets:
            context, seconds, calls = compress_to_budget(
                compress, record["context"], total * percent // 100,
                lambda text: len(tokenizer.encode(text)), percent,
            )
            used = len(tokenizer.encode(context))
            rows.append(prompt_row(
                record, args.type, f"llmlingua2_{percent}",
                build_prompt(record, args.type, context=context),
                compressor_seconds=seconds, compressor_model=MODEL_NAME,
                compressor_device=args.device, compressor_calls=calls,
                context_tokens=total, compressed_context_tokens=used,
                budget_missed=used > total * percent // 100,
            ))
    write_rows(rows, args.output, args.tokenizer_model, tokenizer)


if __name__ == "__main__":
    main()
