"""Build long real-text question-answering cases from SQuAD 2.0 and UA-SQuAD.

UA-SQuAD (MIT) translates SQuAD 2.0 (CC BY-SA 4.0) and keeps question ids, so every case
has parallel Ukrainian and English versions. The same questions appear at every length:
the source paragraph is hidden among paragraphs from other articles.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import urllib.request
from pathlib import Path
from typing import Any

from prepare_squad import fetch_dataset, flatten_dataset
from ua_squad_corrections import AMBIGUOUS, ANSWERABLE

UA_URL = "https://huggingface.co/datasets/FIdo-AI/ua-squad/resolve/main/val.json"
UA_SHA256 = "5ff2384d103eb7d4ccb317c8071bd7b2a5a23b221188d8cd0514a85d305745b4"
LENGTH_TIERS = {"short": 0, "medium": 1000, "long": 2500}
POSITIONS = ("start", "middle", "end")


def fetch_ukrainian(path: Path) -> dict[str, Any]:
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(UA_URL, timeout=120) as response:
            path.write_bytes(response.read())
    content = path.read_bytes()
    if hashlib.sha256(content).hexdigest() != UA_SHA256:
        raise ValueError(f"Unexpected UA-SQuAD checksum for {path}")
    return json.loads(content)


def usable(item: dict[str, Any]) -> bool:
    """Keep unanswerable questions and short answers that occur in the context."""
    if item["is_unanswerable"]:
        return not item["answers"]
    return any(a in item["context"] and len(a.split()) <= 5 for a in item["answers"])


def is_translated(item: dict[str, Any]) -> bool:
    """UA-SQuAD leaves some questions in English."""
    return bool(re.search("[а-яіїєґ]", item["question"], re.IGNORECASE))


def correct_ukrainian(ukrainian: dict[str, Any], english: dict[str, Any]) -> None:
    """Fix the reference of a question whose Ukrainian translation has another meaning."""
    question_id = ukrainian["question_id"]
    if question_id in AMBIGUOUS:
        for record in (ukrainian, english):
            record["ambiguous"] = True
    if question_id in ANSWERABLE:
        question, answers, english_answers = ANSWERABLE[question_id]
        ukrainian.update(
            case_type="answerable", answers=answers, is_unanswerable=False,
            answers_en=english_answers, corrected=True,
        )
        ukrainian["ideal_translation"]["question"] = question


def build_records(
    english: list[dict[str, Any]], ukrainian: list[dict[str, Any]], questions: int, seed: int,
    extra_test: int = 0,
) -> list[dict[str, Any]]:
    """Pair the languages by question id and hide each paragraph among distractors.

    Extra test questions are appended, so they do not change the first ones.
    """
    rng = random.Random(seed)
    uk_by_id = {item["id"]: item for item in ukrainian}
    pairs = [
        (uk_by_id[item["id"]], item) for item in english
        if item["id"] in uk_by_id and usable(item) and usable(uk_by_id[item["id"]])
        and item["is_unanswerable"] == uk_by_id[item["id"]]["is_unanswerable"]
    ]
    # One entry per paragraph: (title, Ukrainian text, English text).
    paragraphs = list(dict.fromkeys((en["title"], uk["context"], en["context"])
                                    for uk, en in pairs))
    selected = []
    extra = []
    for unanswerable in (False, True):
        pool = [pair for pair in pairs if pair[1]["is_unanswerable"] == unanswerable]
        rng.shuffle(pool)
        titles: set[str] = set()
        for pair in pool:
            if pair[1]["title"] not in titles and len(titles) < questions // 2:
                titles.add(pair[1]["title"])
                selected.append(pair)
        # At most one more question per article, always about another paragraph.
        used = {pair[1]["context"] for pair in selected + extra}
        titles = set()
        for pair in pool:
            title, context = pair[1]["title"], pair[1]["context"]
            if (len(titles) < extra_test // 2 and title not in titles
                    and context not in used and is_translated(pair[0])):
                titles.add(title)
                extra.append(pair)

    records = []
    for number, (uk, en) in enumerate(selected + extra):
        distractors = [p for p in paragraphs if p[0] != en["title"]]
        rng.shuffle(distractors)
        if not is_translated(uk):  # after the shuffle, so the other cases do not change
            continue
        position = POSITIONS[number % 3]
        for tier, target_words in LENGTH_TIERS.items():
            chosen: list[tuple[str, str, str]] = []
            words = len(en["context"].split())
            for paragraph in distractors:
                if words >= target_words:
                    break
                chosen.append(paragraph)
                words += len(paragraph[2].split())
            index = {"start": 0, "middle": len(chosen) // 2, "end": len(chosen)}[position]
            chosen.insert(index, (en["title"], uk["context"], en["context"]))
            for column, (language, item) in enumerate((("uk", uk), ("en", en)), 1):
                records.append({
                    "id": f"real-{tier}-{number + 1:02d}-{language}",
                    "pair_id": f"real-{tier}-{number + 1:02d}",
                    "question_id": item["id"],
                    "case_type": "unanswerable" if en["is_unanswerable"] else "answerable",
                    "length_tier": tier,
                    # Every length of one question stays in the same split.
                    "split": (
                        "dev" if number < len(selected) and number % 5 == 0 else "test"
                    ),
                    "context": "\n".join(paragraph[column] for paragraph in chosen),
                    "question": item["question"],
                    "answers": item["answers"],
                    "is_unanswerable": en["is_unanswerable"],
                    "source": "UA-SQuAD val" if language == "uk" else "SQuAD 2.0 dev",
                    "language": language,
                    "position": position,
                })
            # The human-written English original is the ceiling for translation methods.
            records[-2]["ideal_translation"] = {
                field: records[-1][field] for field in ("context", "question")
            }
            correct_ukrainian(records[-2], records[-1])
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--questions", type=int, default=40)
    parser.add_argument("--extra-test", type=int, default=40,
                        help="Additional questions that only go to the test split.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--output", type=Path, default=Path("data/processed/real-long-qa.jsonl"))
    args = parser.parse_args()
    english = flatten_dataset(fetch_dataset(args.raw_dir / "squad-v2-dev.json"))
    ukrainian = flatten_dataset(fetch_ukrainian(args.raw_dir / "ua-squad-val.json"))
    records = build_records(english, ukrainian, args.questions, args.seed, args.extra_test)
    with args.output.open("w", encoding="utf-8") as output:
        for record in records:
            output.write(json.dumps(record, ensure_ascii=False) + "\n")
    print(f"Wrote {len(records)} records to {args.output}")


if __name__ == "__main__":
    main()
