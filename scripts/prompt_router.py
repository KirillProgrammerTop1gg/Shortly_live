"""Choose a compression method for a Ukrainian prompt from the final tables of the project.

Three questions are answered one by one: what the task is, what the text is like and how
well the model knows Ukrainian. The method then follows from a fixed table, so the choice
can always be explained. The task is recognised by rules, without a neural network; a
local LLM or Jev (TypeSafe AI) can replace the rules, but the table stays the same.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import urllib.request
from collections import Counter
from collections.abc import Callable
from dataclasses import asdict, dataclass
from itertools import pairwise
from pathlib import Path

from prepare_prompts import SENTENCE_BOUNDARY, lemma, lemmas

TASKS = {
    "fact": "Знайти в тексті один факт: ім'я, місце, дату, число, причину або назву.",
    "reasoning": "Розв'язати задачу: обчислити, зробити логічний висновок, знайти "
                 "закономірність, виконати або написати код.",
    "conditions": "Зібрати всі об'єкти за умовою, скласти повний список чи таблицю або "
                  "ухвалити рішення за правилами.",
}
TEXTS = {
    "mixed": "абзаци на різні теми",
    "coherent": "зв'язний текст або короткий уривок",
    "uniform": "багато однотипних описів",
}
METHODS = {
    "none": "без стиснення",
    "bm25": "BM25 з лемами, 50 %",
    "translate": "нейропереклад англійською",
    "translate+bm25": "нейропереклад + BM25, 50 %",
}


@dataclass(frozen=True)
class Model:
    """What the choice depends on: Ukrainian below 80 % on native texts, and speed."""

    weak: bool = False
    slow: bool = False


MODELS = {
    "Qwen2.5 14B": Model(slow=True), "Qwen2.5 7B": Model(), "Qwen3.5 9B": Model(),
    "Qwen3.5 4B": Model(), "Qwen3.5 2B": Model(weak=True), "Gemma 3 4B": Model(),
    "Gemma 4 E4B": Model(), "Llama 3.2 3B": Model(weak=True), "Phi-3.5 Mini": Model(weak=True),
}


@dataclass(frozen=True)
class Decision:
    task: str
    text: str
    method: str
    reason: str


def choose(task: str, text: str, model: Model, allow_loss: bool = False) -> tuple[str, str]:
    """The table of recommendations: a method and the reason for it."""
    if task == "conditions":
        return "none", "важлива кожна умова, тому скорочення робить відповідь неповною"
    if task == "reasoning":
        if model.weak:
            return "translate", "модель слабка в українській, а переклад зберігає всю умову"
        return "none", "для розв'язання потрібне майже кожне речення"
    if text == "uniform":
        return "bm25", "леми дають змогу знайти потрібний опис серед схожих"
    if text == "mixed":
        if model.weak or model.slow:
            return "translate+bm25", "зайві абзаци можна прибрати, а переклад окупається"
        return "bm25", "відповідь в одному-двох реченнях, решта тексту про інше"
    if model.weak:
        return "translate", "модель слабка в українській, а відбір речень у зв'язному тексті ризикований"
    if allow_loss:
        return "bm25", "дозволено втратити близько 5 п. п. якості заради економії"
    return "none", "у зв'язному тексті кожен метод погіршує частину відповідей"


# --- The task, by rules ---------------------------------------------------------------

CODE = re.compile(r"```|^\s*(?:def|for|while|import|print)\b.*[:(]", re.MULTILINE)
CONDITIONS = re.compile(
    r"\b(?:масив\w*|таблиц\w+|перелік\w*|спис(?:ок|ку)|усіх|всіх|усі|всі|кожн\w+|"
    r"лише т[іеу]\w*|крім|окрім|перелічи\w*|випиши\w*|"
    r"за правилами|згідно з правилами|чи (?:можна|дозволено|має право)|"
    r"рішення (?:за|щодо|треба))\b", re.IGNORECASE)
REASONING = re.compile(
    r"\b(?:обчисли\w*|розрахуй\w*|порахуй\w*|розв['’ʼ]яж\w*|решт[аиу]|разом|загалом|"
    r"на скільки|у скільки разів|скільки (?:часу|хвилин|годин|днів) (?:потрібно|знадобиться)|"
    r"через скільки|наступн\w+ (?:число|елемент|член)|(?:число|елемент)\w* .*наступн\w+|"
    r"закономірн\w+|чи істинн\w+|хто з них|"
    r"чому дорівнює|який висновок|варіанти|координат\w*|перетвор\w+|"
    r"вигідніш\w+|дешевш\w+|функці\w+|програм[аиу]|змінн\w+|код\w*|помилк\w+)\b", re.IGNORECASE)
AMOUNT = re.compile(r"^\W*(?:скільки|яке число|яка сума|який результат|котрий|хто)\b", re.IGNORECASE)


def task_by_rules(context: str, question: str) -> str:
    if CODE.search(context) or CODE.search(question):
        return "reasoning"
    if re.match(r"\W*чи (?:правда|випливає)\b", question, re.IGNORECASE):
        return "reasoning"
    if CONDITIONS.search(question):
        return "conditions"
    words = len(context.split())
    if words <= 200 and REASONING.search(question):
        return "reasoning"
    # A short text full of numbers with a question about an amount is a word problem.
    if words <= 120 and AMOUNT.search(question) and len(re.findall(r"\d+", context)) >= 4:
        return "reasoning"
    return "fact"


# --- The task, by a model -------------------------------------------------------------

def excerpt(context: str, limit: int = 600) -> str:
    """The beginning is enough to recognise the task and keeps the call short."""
    return context if len(context) <= limit else context[:limit] + "…"


def post(url: str, payload: dict, headers: dict[str, str] | None = None) -> dict:
    request = urllib.request.Request(
        url, json.dumps(payload).encode(),
        {"Content-Type": "application/json", **(headers or {})})
    with urllib.request.urlopen(request, timeout=120) as response:
        return json.load(response)


def task_by_llm(url: str) -> Callable[[str, str], str]:
    """Ask a local model behind an OpenAI-compatible server, such as llama-server."""
    options = "\n".join(f"{i}. {text}" for i, text in enumerate(TASKS.values(), 1))

    def classify(context: str, question: str) -> str:
        prompt = (f"Визнач тип завдання. Саме завдання не виконуй.\n{options}\n\n"
                  f"Початок тексту: {excerpt(context)}\n\nЗавдання: {question}\n\n"
                  "Відповідай лише номером типу: 1, 2 або 3.")
        reply = post(f"{url}/v1/chat/completions", {
            "messages": [{"role": "user", "content": prompt}], "temperature": 0,
            "max_tokens": 8, "chat_template_kwargs": {"enable_thinking": False}})
        found = re.search(r"[123]", reply["choices"][0]["message"]["content"])
        return list(TASKS)[int(found[0]) - 1] if found else task_by_rules(context, question)

    return classify


def task_by_jev(key: str, url: str = "https://api.typesafe.ai/v1/systemone"
                ) -> Callable[[str, str], str]:
    """Ask Jev, a cloud model that picks an option instead of writing text.

    The question and the beginning of the text leave the computer.
    """
    def classify(context: str, question: str) -> str:
        reply = post(url, {
            "model": "jev-latest",
            "state": {"text": excerpt(context), "task": question},
            "questions": {"kind": {
                "type": "choice", "instructions": "Який це тип завдання?", "criteria": TASKS}},
        }, {"Authorization": f"Bearer {key}"})
        choice = reply["answers"]["kind"]["choice"]
        return choice if choice in TASKS else task_by_rules(context, question)

    return classify


# --- The text -------------------------------------------------------------------------

UNIFORM_SHARE = 0.4
COHESION = 0.06
BLOCK_WORDS = 60


def sentence_words(sentence: str) -> frozenset[str]:
    """Lemmas without names and numbers, so that similar descriptions look the same."""
    plain = re.sub(r"«[^»]*»|\d+|(?<=[^.!?]\s)[А-ЯІЇЄҐ][\w'’ʼ-]*", " ", sentence)
    return frozenset(lemmas(plain))


def uniform_share(context: str) -> float:
    """Share of sentences that have at least two close copies in the same text."""
    sentences = [words for part in SENTENCE_BOUNDARY.split(context)[::2]
                 if len(words := sentence_words(part)) >= 3][:200]
    if len(sentences) < 8:
        return 0.0
    repeated = sum(
        sum(len(one & other) >= 0.6 * len(one | other) for other in sentences) >= 3
        for one in sentences)
    return repeated / len(sentences)


def blocks(context: str) -> list[Counter[str]]:
    """Paragraphs joined to a comparable size, as counts of their longer lemmas."""
    parts, current = [], []
    for paragraph in filter(str.strip, context.split("\n")):
        current.append(paragraph)
        if sum(len(p.split()) for p in current) >= BLOCK_WORDS:
            parts.append(" ".join(current))
            current = []
    return [Counter(lemma(w) for w in re.findall(r"\w{5,}", part.lower())) for part in parts]


def cohesion(context: str) -> float:
    """Mean cosine similarity of neighbouring blocks: low when the topic keeps changing."""
    def cosine(a: Counter[str], b: Counter[str]) -> float:
        norm = (sum(v * v for v in a.values()) * sum(v * v for v in b.values())) ** 0.5
        return sum(a[w] * b[w] for w in a) / norm if norm else 0.0

    values = [cosine(a, b) for a, b in pairwise(blocks(context))]
    return sum(values) / len(values) if values else 1.0


def text_kind(context: str) -> str:
    if uniform_share(context) >= UNIFORM_SHARE:
        return "uniform"
    if len(blocks(context)) >= 4 and cohesion(context) < COHESION:
        return "mixed"
    return "coherent"


def route(context: str, question: str, model: Model = Model(),
          classify: Callable[[str, str], str] = task_by_rules,
          allow_loss: bool = False) -> Decision:
    task, text = classify(context, question), text_kind(context)
    return Decision(task, text, *choose(task, text, model, allow_loss))


def classifier(name: str, llm_url: str | None = None) -> Callable[[str, str], str]:
    if name == "rules":
        return task_by_rules
    if name == "llm":
        if not llm_url:
            raise SystemExit("--classifier llm needs --llm-url")
        return task_by_llm(llm_url.rstrip("/"))
    if key := os.environ.get("TYPESAFE_API_KEY"):
        return task_by_jev(key)
    raise SystemExit("--classifier jev needs the TYPESAFE_API_KEY environment variable")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--context", type=Path, required=True, help="Text file.")
    parser.add_argument("--question", required=True)
    parser.add_argument("--model", choices=MODELS, default="Qwen3.5 9B")
    parser.add_argument("--classifier", choices=("rules", "llm", "jev"), default="rules")
    parser.add_argument("--llm-url", help="Server for --classifier llm.")
    parser.add_argument("--allow-loss", action="store_true",
                        help="Save tokens on coherent texts at the cost of some quality.")
    args = parser.parse_args()
    decision = route(args.context.read_text(encoding="utf-8"), args.question,
                     MODELS[args.model], classifier(args.classifier, args.llm_url),
                     args.allow_loss)
    print(json.dumps({**asdict(decision), "method_name": METHODS[decision.method]},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
