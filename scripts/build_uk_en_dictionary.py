"""Build a small Ukrainian-English word dictionary from Wiktionary data (kaikki.org).

The source is CC BY-SA 4.0 text extracted from Wiktionary by Wiktextract.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

# Function words come first: their Wiktionary glosses are descriptions, not translations.
OVERRIDES = {
    "і": "and", "й": "and", "та": "and", "а": "and", "але": "but", "або": "or", "чи": "or",
    "у": "in", "в": "in", "на": "on", "з": "from", "із": "from", "зі": "from", "до": "to",
    "від": "from", "для": "for", "про": "about", "за": "for", "при": "at", "по": "by",
    "не": "not", "ні": "no", "без": "without", "крім": "except", "окрім": "except",
    "лише": "only", "тільки": "only", "якщо": "if", "що": "that", "який": "which",
    "як": "how", "де": "where", "коли": "when", "хто": "who", "скільки": "how many",
    "це": "this", "цей": "this", "він": "he", "вона": "she", "воно": "it", "вони": "they",
    "його": "its", "її": "her", "їх": "their", "бути": "be", "є": "is", "тис": "thousand",
    "млн": "million", "грн": "UAH", "гривня": "UAH", "кожен": "each", "кожний": "each",
    # Frequent words whose first gloss or lemma belongs to a homonym. They were found in
    # UA-SQuAD paragraphs that are not used in the evaluation datasets.
    "рок": "year", "ніж": "than", "мати": "have", "має": "have", "мають": "have",
    "мав": "had", "мала": "had", "мало": "had", "мали": "had", "став": "became",
    "стала": "became", "стало": "became", "стали": "became", "робота": "work",
    "роботи": "work", "число": "number", "числа": "number", "чисел": "number",
    "дані": "data", "даних": "data", "даними": "data", "шлях": "way", "шляху": "way",
    "води": "water", "включати": "include", "включаючи": "including", "різні": "different",
    "рівні": "levels", "рівень": "level", "мережа": "network", "мережі": "network",
    "північ": "north", "південь": "south", "пари": "steam", "через": "because of",
    "могти": "can", "можна": "can", "хоча": "although", "вже": "already",
    "замість": "instead of", "понад": "over", "влада": "power", "влади": "power",
    "чином": "way", "використовуючи": "using", "незважаючи": "despite", "найбільш": "most",
    "особливо": "especially", "пізніше": "later", "повинні": "must", "повинен": "must",
    "оскільки": "because", "згідно": "according", "вздовж": "along", "форма": "form",
    "форми": "form", "клітина": "cell", "зростання": "growth", "зниження": "decrease",
    "отримання": "obtaining", "збільшення": "increase", "використовуватися": "be used",
    "вважатися": "be considered", "людей": "people", "люди": "people", "галузь": "field",
    "галузі": "field", "загальний": "general", "назва": "name", "нерівність": "inequality",
    "км": "km", "м": "m", "см": "cm", "кг": "kg",
}
SKIPPED_GLOSS = re.compile(
    r"\b(of|form|plural|singular|letter|alternative|obsolete|spelling|initialism)\b", re.IGNORECASE
)


def simplify(gloss: str) -> str | None:
    """Reduce a dictionary gloss to its first short translation."""
    gloss = re.sub(r"\([^)]*\)", "", gloss)
    first = re.split(r"[,;:/]", gloss)[0].strip(" .")
    first = re.sub(r"^(?:to|a|an|the)\s+", "", first)
    if not first or len(first.split()) > 3 or SKIPPED_GLOSS.search(first):
        return None
    return first


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("data/raw/kaikki-uk.jsonl"))
    parser.add_argument("--output", type=Path, default=Path("data/processed/uk-en-dictionary.json"))
    args = parser.parse_args()
    entries: dict[str, str] = {}
    with args.source.open(encoding="utf-8") as source:
        for line in source:
            item = json.loads(line)
            word = item["word"].lower().replace("’", "'").replace("\u0301", "")
            if word in entries or " " in word or item.get("pos") == "name":
                continue
            for sense in item.get("senses", []):
                if "form-of" in sense.get("tags", []) or not sense.get("glosses"):
                    continue
                if translation := simplify(sense["glosses"][0]):
                    entries[word] = translation
                    break
    entries.update(OVERRIDES)
    args.output.write_text(
        json.dumps(entries, ensure_ascii=False, sort_keys=True, indent=0), encoding="utf-8"
    )
    print(f"Wrote {len(entries)} words to {args.output}")


if __name__ == "__main__":
    main()
