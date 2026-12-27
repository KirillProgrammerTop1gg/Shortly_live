"""Measure the time and GPU energy of the compressors themselves on an idle GPU.

Only the GPU board is measured, so methods that run on the CPU get time but no energy.
"""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from gpu_monitor import GpuMonitor, require_idle_gpu
from llmlingua_compress import compress_to_budget, load_compressor
from prepare_prompts import load_tokenizer, read_jsonl, select_context_token_aware
from translate_prompts import DictionaryTranslator, MarianTranslator, translate_text

ROOT = Path(__file__).resolve().parents[1]
METHODS = ("bm25_50", "translate_dict", "translate_mt_cpu", "translate_mt_cuda", "llmlingua2_50")


def load(method: str, tokenizer: Any) -> Callable[[dict[str, Any]], Any]:
    """Return a function that compresses one record the way the prompt scripts do."""
    def half(record: dict[str, Any]) -> int:
        return len(tokenizer.encode(record["context"])) // 2

    if method == "bm25_50":
        return lambda record: select_context_token_aware(
            record["context"], record["question"], half(record), tokenizer
        )
    if method == "llmlingua2_50":
        compress = load_compressor(str(ROOT / "models/llmlingua-2"), "cuda")
        return lambda record: compress_to_budget(
            compress, record["context"], half(record),
            lambda text: len(tokenizer.encode(text)), 50,
        )
    if method == "translate_dict":
        translator: Any = DictionaryTranslator(ROOT / "data/processed/uk-en-dictionary.json")
    else:
        translator = MarianTranslator(
            str(ROOT / "models/opus-mt-tc-big-zle-en"), method.rsplit("_", 1)[1]
        )

    def translate(record: dict[str, Any]) -> None:
        if method == "translate_dict":
            translator.cache.clear()  # Repeats must not reuse the words of the first pass.
        keep_names = method == "translate_dict" or "answers" not in record
        for field in ("context", "question"):
            translate_text(record[field], translator, keep_names)

    return translate


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--tokenizer-model", default="Qwen/Qwen2.5-1.5B-Instruct")
    args = parser.parse_args()

    records = [(path.name.split(".")[0], row) for path in args.records for row in read_jsonl(path)]
    tokenizer = load_tokenizer(args.tokenizer_model)
    idle_watts = require_idle_gpu()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as stream:
        for method in args.methods:
            compress = load(method, tokenizer)
            for _, record in records[:2]:
                compress(record)
            on_gpu = method in {"translate_mt_cuda", "llmlingua2_50"}
            for repeat in range(args.repeats):
                for group, record in records:
                    with GpuMonitor(precise_energy=True, idle_watts=idle_watts) as monitor:
                        started = time.perf_counter()
                        compress(record)
                        seconds = time.perf_counter() - started
                    gpu = monitor.metrics()
                    stream.write(json.dumps({
                        "id": record["id"], "group": group, "method": method, "repeat": repeat,
                        "seconds": seconds, "device": "cuda" if on_gpu else "cpu",
                        "gpu_energy_joules": gpu["gpu_energy_joules_est"] if on_gpu else None,
                        "gpu_energy_net_joules": gpu["gpu_energy_net_joules"] if on_gpu else None,
                    }) + "\n")
                    stream.flush()
            print(f"{method} done", flush=True)


if __name__ == "__main__":
    main()
