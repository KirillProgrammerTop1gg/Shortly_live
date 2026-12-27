"""Generate cases where the model must apply shop rules to one customer request.

Finding a fact is not enough: the answer follows from a deadline, an exception and
negations taken together. The correct decision is computed from the same facts that the
text states. Ukrainian and English versions share all facts.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

LANGUAGES = ("uk", "en")
REFUND, EXCHANGE, REJECT = 1, 2, 3
# Outcomes by repeat; the first repeat is the dev split. New repeats go to the end, so the
# earlier cases stay the same; 40% of the test cases are rejected.
CASE_TYPES = {
    "deadline": (REJECT, REFUND, REJECT, REJECT, REFUND, REJECT, REFUND, REJECT),
    "used": (REJECT,) * 8,
    "exception": (REFUND,) * 8,
    "no_receipt": (EXCHANGE,) * 8,
    "combined": (EXCHANGE, EXCHANGE, REJECT, EXCHANGE, EXCHANGE, REJECT, REJECT, EXCHANGE),
}
TIERS = {"short": 6, "medium": 24, "long": 60}  # Requests in one text.
FLAGS = ("receipt", "used", "defect")
GOODS = [
    ("чайник", "kettle"), ("праска", "iron"), ("рюкзак", "backpack"), ("лампа", "lamp"),
    ("навушники", "headphones"), ("блендер", "blender"), ("годинник", "watch"),
    ("клавіатура", "keyboard"), ("ковдра", "blanket"), ("парасолька", "umbrella"),
    ("фен", "hair dryer"), ("тостер", "toaster"),
]
TEXT = {
    "uk": {
        "rules": (
            "Правила магазину. "
            "Якщо від дня покупки минуло більше ніж {window} днів, у зверненні відмовляють. "
            "Якщо товаром уже користувалися, у зверненні відмовляють, крім випадків, коли "
            "товар має брак. "
            "В інших випадках магазин повертає кошти. "
            "Відсутність чека не є підставою для відмови, але без чека товар лише обмінюють."
        ),
        "first": "Звернення №{number}: клієнт купив товар «{good}» {days}.",
        "second": "У зверненні №{number} також зазначено: {details}.",
        "days": ("{days} день тому", "{days} дні тому", "{days} днів тому"),
        "receipt": ("чека немає", "чек є"),
        "used": ("товаром не користувалися", "товаром уже користувалися"),
        "defect": ("браку не виявлено", "товар має брак"),
        "question": (
            "Яке рішення за правилами магазину треба ухвалити щодо звернення №{number}? "
            "Варіанти: 1 - повернути кошти; 2 - обміняти товар; 3 - відмовити у зверненні. "
            "Поверни JSON-об'єкт із полями в такому порядку: "
            "days - скільки днів минуло від покупки; "
            "limit - скільки днів дозволяють правила; "
            "late - true, якщо days більше ніж limit, інакше false; "
            "used - чи користувалися товаром (true або false); "
            "defect - чи має товар брак (true або false); "
            "receipt - чи є чек (true або false); "
            "decision - номер варіанта."
        ),
    },
    "en": {
        "rules": (
            "Shop rules. "
            "If more than {window} days have passed since the purchase, the request is rejected. "
            "If the product has already been used, the request is rejected, except when the "
            "product is defective. "
            "In other cases the shop refunds the money. "
            "A missing receipt is not a reason for rejection, but without a receipt the product "
            "is only exchanged."
        ),
        "first": 'Request {number}: the customer bought the product "{good}" {days}.',
        "second": "Request {number} also states: {details}.",
        "days": ("{days} days ago",) * 3,
        "receipt": ("there is no receipt", "there is a receipt"),
        "used": ("the product has not been used", "the product has already been used"),
        "defect": ("no defects were found", "the product is defective"),
        "question": (
            "Which decision must be made on request {number} under the shop rules? "
            "Options: 1 - refund the money; 2 - exchange the product; 3 - reject the request. "
            "Return a JSON object with the fields in this order: "
            "days - how many days have passed since the purchase; "
            "limit - how many days the rules allow; "
            "late - true if days is greater than limit, otherwise false; "
            "used - whether the product has been used (true or false); "
            "defect - whether the product is defective (true or false); "
            "receipt - whether there is a receipt (true or false); "
            "decision - the number of the option."
        ),
    },
}


def decide(facts: dict[str, Any], window: int) -> int:
    """Apply the shop rules to the facts of one request."""
    if facts["days"] > window or (facts["used"] and not facts["defect"]):
        return REJECT
    return REFUND if facts["receipt"] else EXCHANGE


def random_facts(rng: random.Random, window: int) -> dict[str, Any]:
    late = rng.random() < 0.4
    return {
        "days": rng.randint(window + 1, 2 * window) if late else rng.randint(2, window),
        **{flag: rng.random() < 0.5 for flag in FLAGS},
    }


def target_facts(
    rng: random.Random, case_type: str, outcome: int, window: int
) -> dict[str, Any]:
    """Return facts whose decision depends on the rule that the case type tests."""
    facts = {"receipt": True, "used": False, "defect": False, "days": rng.randint(2, window)}
    if case_type == "deadline":
        # The limit itself is still allowed.
        return {**facts, "days": window if outcome == REFUND else rng.randint(window + 1, window + 5)}
    if case_type == "used":
        return {**facts, "used": True}
    if case_type == "exception":
        return {**facts, "used": True, "defect": True}
    if case_type == "no_receipt":
        return {**facts, "receipt": False}
    # Two rules together: the exception without a receipt, or a defect after the deadline.
    if outcome == REJECT:
        return {**facts, "used": True, "defect": True,
                "days": rng.randint(window + 1, window + 5)}
    return {**facts, "used": True, "defect": True, "receipt": False}


def plural_form(count: int) -> int:
    """Return the Ukrainian plural form: 1 день, 2 дні, 5 днів. English needs only the first."""
    if count % 10 == 1 and count % 100 != 11:
        return 0
    return 1 if count % 10 in (2, 3, 4) and count % 100 not in (12, 13, 14) else 2


def render_request(request: dict[str, Any], language: str) -> str:
    index, text, facts = LANGUAGES.index(language), TEXT[language], request["facts"]
    days = text["days"][plural_form(facts["days"])].format(days=facts["days"])
    return " ".join([
        text["first"].format(number=request["number"], good=request["good"][index], days=days),
        text["second"].format(
            number=request["number"], details=", ".join(text[f][facts[f]] for f in FLAGS)
        ),
    ])


def build_case(rng: random.Random, case_type: str, outcome: int, tier: str) -> list[dict[str, Any]]:
    window = rng.choice((10, 15, 20, 25, 30))  # "Більше ніж N днів" fits these.
    facts = target_facts(rng, case_type, outcome, window)
    if decide(facts, window) != outcome:
        raise AssertionError(f"{case_type}: facts do not lead to option {outcome}: {facts}")
    numbers = rng.sample(range(200, 1000), TIERS[tier])
    requests = [
        {"number": number, "good": rng.choice(GOODS), "facts": random_facts(rng, window)}
        for number in numbers
    ]
    target = rng.randrange(len(requests))
    requests[target]["facts"] = facts

    records = []
    for language in LANGUAGES:
        text = TEXT[language]
        records.append({
            "task_type": "structured_extraction",
            "context": "\n".join([
                text["rules"].format(window=window),
                *(render_request(request, language) for request in requests),
            ]),
            "question": text["question"].format(number=numbers[target]),
            # The facts are scored apart from the decision, to tell lost facts from bad logic.
            "expected": {
                "days": facts["days"], "limit": window, "late": facts["days"] > window,
                **{flag: facts[flag] for flag in ("used", "defect", "receipt")},
                "decision": outcome,
            },
            "constraints": ["valid_json", f"rule_{case_type}"],
            "language": language,
        })
    ukrainian, english = records
    ukrainian["ideal_translation"] = {key: english[key] for key in ("context", "question")}
    return records


def generate(seed: int) -> list[dict[str, Any]]:
    records = []
    for case_type, outcomes in CASE_TYPES.items():
        for tier in TIERS:
            for repeat, outcome in enumerate(outcomes, 1):
                pair_id = f"decision-{case_type}-{tier}-{repeat:02d}"
                rng = random.Random(f"{seed}:{pair_id}")
                for record in build_case(rng, case_type, outcome, tier):
                    records.append({
                        "id": f"{pair_id}-{record['language']}", "pair_id": pair_id,
                        "case_type": case_type, "length_tier": tier,
                        "split": "dev" if repeat == 1 else "test", **record,
                    })
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--output", type=Path, default=Path("data/processed/decision-rules.jsonl")
    )
    args = parser.parse_args()
    records = generate(args.seed)
    with args.output.open("w", encoding="utf-8") as output:
        for record in records:
            output.write(json.dumps(record, ensure_ascii=False) + "\n")
    print(f"Wrote {len(records)} records to {args.output}")


if __name__ == "__main__":
    main()
