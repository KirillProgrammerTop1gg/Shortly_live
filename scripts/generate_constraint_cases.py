"""Generate extraction cases whose answer depends on a negation, exception or unit.

These are the details that prompt compression can silently drop. Ukrainian and English
versions share the same facts, and references are computed from those facts.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

LANGUAGES = ("uk", "en")
CASE_TYPES = ("negated_attribute", "except_category", "only_condition", "threshold", "units")
ITEMS = [
    # (Ukrainian, English, category)
    ("рис", "rice", 0), ("гречка", "buckwheat", 0), ("цукор", "sugar", 0),
    ("борошно", "flour", 0), ("сочевиця", "lentils", 0),
    ("яблука", "apples", 1), ("груші", "pears", 1), ("банани", "bananas", 1),
    ("морква", "carrots", 1), ("картопля", "potatoes", 1),
    ("печиво", "cookies", 2), ("халва", "halva", 2), ("мармелад", "marmalade", 2),
    ("пастила", "pastila", 2), ("шоколад", "chocolate", 2),
]
CATEGORIES = (("бакалія", "groceries"), ("овочі та фрукти", "produce"), ("солодощі", "sweets"))
UNITS = (("кг", "kg"), ("г", "g"))
TEXT = {
    "uk": {
        "item": [
            "Позиція «{name}» належить до категорії «{category}», залишок — {amount} {unit}.",
            "На складі є «{name}» (категорія «{category}»), кількість становить {amount} {unit}.",
        ],
        True: "Цей товар потребує охолодження.",
        False: "Цей товар не потребує охолодження.",
        "filler": [
            "Накладну перевірив черговий працівник.",
            "Упаковку оглянули під час прийому.",
            "Запис внесено до електронного журналу.",
        ],
        "return": "Поверни JSON-об'єкт із масивом items у порядку появи в тексті.",
        "fields": "Для кожного товару вкажи name і amount (число).",
        "unit_fields": "Для кожного товару вкажи name, amount (число) і unit точно як у тексті. "
                       "Не переводь одиниці.",
        "negated_attribute": "Включи товари, які не потребують охолодження.",
        "except_category": "Включи всі товари, крім категорії «{category}».",
        "only_condition": "Включи лише товари категорії «{category}», які потребують охолодження.",
        "threshold": "Включи товари, залишок яких не менший ніж {limit} кг.",
        "units": "Включи лише товари, залишок яких указано в грамах.",
    },
    "en": {
        "item": [
            'The item "{name}" belongs to the category "{category}", with {amount} {unit} left.',
            ('The warehouse has "{name}" (category "{category}"), and the quantity is '
             "{amount} {unit}."),
        ],
        True: "This product requires refrigeration.",
        False: "This product does not require refrigeration.",
        "filler": [
            "The delivery note was checked by the employee on duty.",
            "The packaging was inspected on arrival.",
            "The entry was added to the electronic log.",
        ],
        "return": "Return a JSON object with an items array in the order used in the text.",
        "fields": "For each product, give name and amount (a number).",
        "unit_fields": "For each product, give name, amount (a number) and unit exactly as in "
                       "the text. Do not convert units.",
        "negated_attribute": "Include products that do not require refrigeration.",
        "except_category": 'Include all products except the category "{category}".',
        "only_condition": 'Include only products in the category "{category}" that require '
                          "refrigeration.",
        "threshold": "Include products with no less than {limit} kg left.",
        "units": "Include only products whose stock is given in grams.",
    },
}


def matches(item: dict[str, Any], case_type: str, category: int, limit: int) -> bool:
    return {
        "negated_attribute": not item["cold"],
        "except_category": item["category"] != category,
        "only_condition": item["category"] == category and item["cold"],
        "threshold": item["amount"] >= limit,
        "units": item["unit"] == 1,
    }[case_type]


def build_pair(rng: random.Random, case_type: str) -> list[dict[str, Any]]:
    """Build one case in both languages, with between two and seven expected items."""
    while True:
        category = rng.randrange(len(CATEGORIES))
        items = []
        for uk, en, item_category in rng.sample(ITEMS, 10):
            # Only the unit cases mix units, so other rules stay unambiguous.
            unit = rng.randrange(2) if case_type == "units" else 0
            items.append({
                "name": (uk, en), "category": item_category, "cold": rng.random() < 0.5,
                "unit": unit,
                "amount": rng.randrange(150, 950, 50) if unit else rng.randrange(3, 90),
                "style": rng.randrange(2), "filler": rng.randrange(3),
            })
        # Use an existing amount as the limit to test the inclusive boundary.
        limit = rng.choice(items)["amount"]
        expected = [item for item in items if matches(item, case_type, category, limit)]
        if 2 <= len(expected) <= 7:
            break

    records = []
    for index, language in enumerate(LANGUAGES):
        text = TEXT[language]
        sentences = []
        for item in items:
            sentences += [
                text["item"][item["style"]].format(
                    name=item["name"][index], category=CATEGORIES[item["category"]][index],
                    amount=item["amount"], unit=UNITS[item["unit"]][index],
                ),
                text[item["cold"]],
                text["filler"][item["filler"]],
            ]
        with_units = case_type == "units"
        rule = text[case_type].format(category=CATEGORIES[category][index], limit=limit)
        records.append({
            "task_type": "structured_extraction",
            "context": " ".join(sentences),
            "question": " ".join([
                text["return"], text["unit_fields" if with_units else "fields"], rule
            ]),
            "expected": {"items": [
                {
                    "name": item["name"][index], "amount": item["amount"],
                    **({"unit": UNITS[item["unit"]][index]} if with_units else {}),
                }
                for item in expected
            ]},
            "constraints": ["valid_json", "preserve_exact_values", f"rule_{case_type}"],
            "language": language,
        })
    return records


def generate(repeats: int, seed: int) -> list[dict[str, Any]]:
    records = []
    for case_type in CASE_TYPES:
        for repeat in range(repeats):
            pair_id = f"constraint-{case_type}-{repeat + 1:02d}"
            rng = random.Random(f"{seed}:{pair_id}")
            for record in build_pair(rng, case_type):
                records.append({
                    "id": f"{pair_id}-{record['language']}", "pair_id": pair_id,
                    "case_type": case_type, "length_tier": "short",
                    "split": "dev" if repeat == 0 else "test", **record,
                })
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=21)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--output", type=Path, default=Path("data/processed/constraint-extraction.jsonl")
    )
    args = parser.parse_args()
    records = generate(args.repeats, args.seed)
    with args.output.open("w", encoding="utf-8") as output:
        for record in records:
            output.write(json.dumps(record, ensure_ascii=False) + "\n")
    print(f"Wrote {len(records)} records to {args.output}")


if __name__ == "__main__":
    main()
