"""Live demonstration: the router picks a method, and the model answers with and without it.

    uv run python scripts/demo.py --example mixed --model "Qwen3.5 9B"
    uv run python scripts/demo.py --context text.txt --question "Хто заснував місто?"
"""

from __future__ import annotations

import argparse
import socket
import tempfile
import time
from collections.abc import Callable
from pathlib import Path
from typing import Self

from prepare_prompts import build_prompt, lemma, lemmas, read_jsonl, select_sentences, terms
from prompt_router import METHODS, MODELS, TASKS, TEXTS, Decision, classifier, route
from run_llamacpp import chat_payload, request_json, server_environment, start_server
from translate_prompts import MarianTranslator, translate_text

GGUF = {
    "Qwen2.5 14B": "gguf-14b/*00001*.gguf", "Qwen2.5 7B": "gguf-7b/*.gguf",
    "Qwen3.5 9B": "gguf-qwen3.5/*9B*.gguf", "Qwen3.5 4B": "gguf-qwen3.5/*-4B*.gguf",
    "Qwen3.5 2B": "gguf-qwen3.5/*-2B*.gguf", "Gemma 3 4B": "gguf-gemma3-4b/*.gguf",
    "Gemma 4 E4B": "gguf-gemma4-e4b/*.gguf", "Llama 3.2 3B": "gguf-llama3.2-3b/*.gguf",
    "Phi-3.5 Mini": "gguf-phi3.5-mini/*.gguf",
}
EXAMPLES = {
    "mixed": ("real-long-qa", "real-long-06-uk"),
    "uniform": ("long-qa", "long-qa-coreference-long-02-uk"),
    "coherent": ("native-qa", "native-modern-01-uk"),
    "reasoning": ("math-tasks", "math-shopping-04-uk"),
    "conditions": ("constraint-extraction", "constraint-negated_attribute-02-uk"),
}


def make_prompt(context: str, question: str, task: str, language: str = "uk") -> str:
    record = {"context": context, "question": question, "language": language}
    return build_prompt(record, "squad") if task == "fact" else f"{context}\n\n{question}"


def compress(context: str, question: str, decision: Decision, count: Callable[[str], int],
             translate: Callable[[list[str]], list[str]] | None = None) -> str:
    """Build the prompt with the chosen method."""
    language, split = "uk", lemmas
    if decision.method.startswith("translate"):
        # As in the experiments: names stay Ukrainian only where the answer must copy them.
        keep = decision.task == "conditions"
        context, question = (translate_text(t, translate, keep)[0] for t in (context, question))
        language, split = "en", terms
    if decision.method.endswith("bm25"):
        context = select_sentences(context, question, count(context) // 2, count, split)
    return make_prompt(context, question, decision.task, language)


class Server:
    """A llama-server that lives as long as the `with` block."""

    def __init__(self, server: Path, model: Path, gpu_layers: int) -> None:
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            port = probe.getsockname()[1]
        self.url = f"http://127.0.0.1:{port}"
        self.log = tempfile.NamedTemporaryFile("w", suffix="-llama.log")  # noqa: SIM115
        self.process = start_server(
            [str(server), "--model", str(model), "--host", "127.0.0.1", "--port", str(port),
             "--ctx-size", "10240", "--parallel", "1", "--n-gpu-layers", str(gpu_layers)],
            server_environment(server), self.url, self.log)

    def __enter__(self) -> Self:
        self.answer("Привіт")  # the first request is always slower
        return self

    def __exit__(self, *_: object) -> None:
        self.process.terminate()
        self.process.wait(timeout=30)
        self.log.close()

    def count(self, text: str) -> int:
        return len(request_json(f"{self.url}/tokenize", {"content": text})["tokens"])

    def answer(self, prompt: str) -> tuple[str, int, float]:
        started = time.perf_counter()
        reply = request_json(f"{self.url}/v1/chat/completions",
                             {**chat_payload(prompt, 256, thinking=False), "cache_prompt": False})
        return (reply["choices"][0]["message"]["content"].strip(),
                reply["usage"]["prompt_tokens"], time.perf_counter() - started)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--example", choices=EXAMPLES)
    source.add_argument("--context", type=Path, help="Text file; needs --question.")
    parser.add_argument("--question")
    parser.add_argument("--model", choices=MODELS, default="Qwen3.5 9B")
    parser.add_argument("--classifier", choices=("rules", "llm", "jev"), default="rules",
                        help="llm asks the answering model itself; jev needs TYPESAFE_API_KEY.")
    parser.add_argument("--allow-loss", action="store_true")
    parser.add_argument("--device", default="cuda", help="Device of the translator.")
    parser.add_argument("--gpu-layers", type=int, help="Default: 40 for 14B, otherwise all.")
    parser.add_argument("--models", type=Path, default=Path("models"))
    parser.add_argument("--data", type=Path, default=Path("data/processed"))
    args = parser.parse_args()
    if args.example:
        dataset, name = EXAMPLES[args.example]
        record = next(r for r in read_jsonl(args.data / f"{dataset}.jsonl") if r["id"] == name)
        context, question = record["context"], record["question"]
    elif args.question:
        context, question = args.context.read_text(encoding="utf-8"), args.question
    else:
        parser.error("--context needs --question")

    server = next(args.models.glob("llama.cpp/*/llama-server"), None)
    model = next(args.models.glob(GGUF[args.model]), None)
    if server is None or model is None:
        raise SystemExit(f"No llama-server or {args.model} in {args.models}/; see README.md")
    layers = args.gpu_layers or (40 if args.model == "Qwen2.5 14B" else 99)
    lemma("слово")  # load the dictionary before the clock starts
    with Server(server, model, layers) as llm:
        started = time.perf_counter()
        decision = route(context, question, MODELS[args.model],
                         classifier(args.classifier, llm.url), args.allow_loss)
        routing = time.perf_counter() - started
        translate = None
        if decision.method.startswith("translate"):
            translate = MarianTranslator(str(args.models / "opus-mt-tc-big-zle-en"), args.device)
            translate(["Перевірка."])
        started = time.perf_counter()
        prompt = compress(context, question, decision, llm.count, translate)
        compression = time.perf_counter() - started
        before = llm.answer(make_prompt(context, question, decision.task))
        after = before if decision.method == "none" else llm.answer(prompt)

    print(f"Завдання:  {question}\nТип:       {TASKS[decision.task]}")
    print(f"Текст:     {TEXTS[decision.text]}\nМетод:     {METHODS[decision.method]}")
    print(f"Чому:      {decision.reason}\nВибір:     {routing:.3f} с\n")
    extra = 0.0 if decision.method == "none" else compression + routing
    print(f"{'':16}{'Токенів':>9}{'Час, с':>9}  Відповідь")
    for title, (text, tokens, seconds), added in (
            ("Без стиснення", before, 0.0), ("Після роутера", after, extra)):
        print(f"{title:16}{tokens:9}{seconds + added:9.2f}  {' '.join(text.split())[:300]}")
    if decision.method != "none":
        print(f"\nЗаощаджено {100 - 100 * after[1] / before[1]:.0f} % токенів")


if __name__ == "__main__":
    main()
