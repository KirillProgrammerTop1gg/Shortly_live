"""Generate long synthetic evaluation cases as parallel Ukrainian and English pairs.

Every case is a fictional project archive. References are computed from the same
facts that the text is rendered from, so models cannot answer from memory and
both languages share one set of facts.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

LANGUAGES = ("uk", "en")
LENGTH_TIERS = {"short": 300, "medium": 1000, "long": 2500}
POSITIONS = ("start", "middle", "end")
QA_TYPES = ("single_fact", "coreference", "two_hop", "correction", "unanswerable")
EXTRACTION_TYPES = ("filter_status", "exception", "missing_field", "ordering", "correction")

PROJECTS = [
    ("Бурштин", "Amber"), ("Маяк", "Beacon"), ("Каскад", "Cascade"), ("Дельта", "Delta"),
    ("Ехо", "Echo"), ("Сокіл", "Falcon"), ("Граніт", "Granite"), ("Горизонт", "Horizon"),
    ("Імпульс", "Impulse"), ("Ялівець", "Juniper"), ("Лагуна", "Lagoon"), ("Меридіан", "Meridian"),
]
FIRST_NAMES = [
    ("Олена", "Olena"), ("Андрій", "Andrii"), ("Марія", "Mariia"), ("Тарас", "Taras"),
    ("Ірина", "Iryna"), ("Богдан", "Bohdan"), ("Софія", "Sofiia"), ("Максим", "Maksym"),
    ("Наталія", "Nataliia"), ("Роман", "Roman"),
]
LAST_NAMES = [
    ("Бондар", "Bondar"), ("Кравець", "Kravets"), ("Мельник", "Melnyk"), ("Шевчук", "Shevchuk"),
    ("Ткач", "Tkach"), ("Гончар", "Honchar"), ("Лисенко", "Lysenko"), ("Савчук", "Savchuk"),
    ("Романюк", "Romaniuk"), ("Коваль", "Koval"),
]
CITIES = [
    ("Львів", "Lviv"), ("Одеса", "Odesa"), ("Харків", "Kharkiv"), ("Дніпро", "Dnipro"),
    ("Полтава", "Poltava"), ("Чернівці", "Chernivtsi"), ("Луцьк", "Lutsk"), ("Суми", "Sumy"),
]
STATUSES = {
    "active": ("активний", "active"),
    "completed": ("завершений", "completed"),
    "cancelled": ("скасований", "cancelled"),
}
FILLER = [
    ("Команда щотижня проводить коротку нараду та фіксує домовленості у спільному журналі.",
     "The team holds a short weekly meeting and records its agreements in a shared log."),
    ("Попередній звіт отримав кілька зауважень щодо оформлення, які вже враховано.",
     "The preliminary report received several formatting remarks that have been addressed."),
    ("Частину обладнання тимчасово передали сусідньому відділу.",
     "Some of the equipment was temporarily handed over to a neighbouring department."),
    ("Консультанти рекомендували спростити внутрішню документацію.",
     "The consultants recommended simplifying the internal documentation."),
    ("Учасники окремо обговорили навчання нових співробітників.",
     "The participants separately discussed training for new employees."),
    ("Архівні матеріали впорядковано за датою надходження.",
     "The archive materials are arranged by the date they were received."),
]
TEXT = {
    "uk": {
        "manager": "Керівник проєкту «{name}» — {manager}.",
        "city": "Місто розташування команди — {city}.",
        "budget": "Бюджет проєкту «{name}» — {budget} тис. грн.",
        "status": "Статус проєкту «{name}» — {status}.",
        "correction": "Уточнення: правильний бюджет проєкту «{name}» — {budget} тис. грн, "
                      "попереднє значення недійсне.",
        "ask_budget": "Який чинний бюджет проєкту «{name}» у тисячах гривень? "
                      "Відповідай лише числом.",
        "ask_city": "У якому місті розташована команда проєкту «{name}»? "
                    "Наведи лише назву міста в називному відмінку.",
        "ask_two_hop": "У якому місті розташована команда проєкту, керівник якого — {manager}? "
                       "Наведи лише назву міста в називному відмінку.",
        "extract": "Поверни JSON-об'єкт із масивом projects, що містить лише активні проєкти. "
                   "Для кожного вкажи name, manager і budget_thousand_uah (число).",
        "document_order": "Збережи порядок появи проєктів у тексті.",
        "budget_order": "Впорядкуй проєкти за спаданням бюджету.",
        "exception": "Не включай проєкти, команда яких розташована в місті {city}.",
        "missing": "Якщо бюджет не вказано, постав null.",
        "corrected": "Якщо бюджет уточнено, використай уточнене значення.",
    },
    "en": {
        "manager": 'The manager of project "{name}" is {manager}.',
        "city": "The team is located in the city of {city}.",
        "budget": 'The budget of project "{name}" is {budget} thousand UAH.',
        "status": 'The status of project "{name}" is {status}.',
        "correction": 'Correction: the right budget of project "{name}" is {budget} thousand UAH; '
                      "the previous value is void.",
        "ask_budget": 'What is the current budget of project "{name}" in thousands of UAH? '
                      "Answer with the number only.",
        "ask_city": 'In which city is the team of project "{name}" located? '
                    "Give the city name only.",
        "ask_two_hop": "In which city is the team of the project managed by {manager} located? "
                       "Give the city name only.",
        "extract": "Return a JSON object with a projects array containing only active projects. "
                   "For each, give name, manager and budget_thousand_uah (a number).",
        "document_order": "Keep the order in which the projects appear in the text.",
        "budget_order": "Sort the projects by budget in descending order.",
        "exception": "Do not include projects whose team is located in {city}.",
        "missing": "If the budget is not stated, use null.",
        "corrected": "If a budget was corrected, use the corrected value.",
    },
}


def build_projects(rng: random.Random, count: int) -> list[dict[str, Any]]:
    """Create projects with unique names, managers and budgets."""
    names = rng.sample([(p, n) for p in PROJECTS for n in range(11, 100)], count)
    managers = rng.sample([(f, s) for f in FIRST_NAMES for s in LAST_NAMES], count)
    budgets = rng.sample(range(101, 1000), count)
    return [
        {
            "name": [f"{part}-{number}" for part in base],
            "manager": [f"{first[i]} {last[i]}" for i in range(2)],
            "budget": budget,
            "corrected_budget": None,
            "city": rng.choice(CITIES),
            "status": rng.choice(("completed", "cancelled")),
            "filler": rng.sample(range(len(FILLER)), 2),
        }
        for (base, number), (first, last), budget in zip(names, managers, budgets, strict=True)
    ]


def render_context(
    projects: list[dict[str, Any]], language: str, name_language: str | None = None
) -> str:
    """Render one paragraph per project, followed by any budget corrections.

    name_language keeps names in another language, as an ideal translator would.
    """
    index, text = LANGUAGES.index(language), TEXT[language]
    name_index = LANGUAGES.index(name_language or language)
    paragraphs, corrections = [], []
    for project in projects:
        name = project["name"][name_index]
        sentences = [
            text["manager"].format(name=name, manager=project["manager"][name_index]),
            text["city"].format(city=project["city"][name_index]),
            FILLER[project["filler"][0]][index],
        ]
        if project["budget"] is not None:
            sentences.append(text["budget"].format(name=name, budget=project["budget"]))
        sentences.append(FILLER[project["filler"][1]][index])
        sentences.append(
            text["status"].format(name=name, status=STATUSES[project["status"]][index])
        )
        paragraphs.append(" ".join(sentences))
        if project["corrected_budget"] is not None:
            corrections.append(
                text["correction"].format(name=name, budget=project["corrected_budget"])
            )
    return "\n".join(paragraphs + corrections)


def project_count(target_words: int) -> int:
    """Return how many project paragraphs give roughly target_words English words."""
    sample = build_projects(random.Random(0), 40)
    return max(6, round(target_words * 40 / len(render_context(sample, "en").split())))


def unused_budget(rng: random.Random, projects: list[dict[str, Any]]) -> int:
    used = {p[key] for p in projects for key in ("budget", "corrected_budget")}
    return rng.choice([value for value in range(101, 1000) if value not in used])


def build_qa_case(
    rng: random.Random, case_type: str, tier: str, position: str
) -> list[dict[str, Any]]:
    """Build one question-answering case in both languages, using the SQuAD schema."""
    projects = build_projects(rng, project_count(LENGTH_TIERS[tier]))
    target = projects[{"start": 0, "middle": len(projects) // 2, "end": -1}[position]]
    question_key = {"coreference": "ask_city", "two_hop": "ask_two_hop"}.get(
        case_type, "ask_budget"
    )
    if case_type == "unanswerable":
        target["budget"] = None
    elif case_type == "correction":
        target["corrected_budget"] = unused_budget(rng, projects)

    records = []
    for index, language in enumerate(LANGUAGES):
        if case_type == "unanswerable":
            answers = []
        elif question_key == "ask_budget":
            answers = [str(target["corrected_budget"] or target["budget"])]
        else:
            answers = [target["city"][index]]
        records.append({
            "context": render_context(projects, language),
            "question": TEXT[language][question_key].format(
                name=target["name"][index], manager=target["manager"][index]
            ),
            "answers": answers,
            "is_unanswerable": not answers,
            "source": "synthetic",
            "language": language,
            "position": position,
        })
    records[0]["ideal_translation"] = {
        "context": render_context(projects, "en", "uk"),
        "question": TEXT["en"][question_key].format(
            name=target["name"][0], manager=target["manager"][0]
        ),
    }
    return records


def build_extraction_case(rng: random.Random, case_type: str, tier: str) -> list[dict[str, Any]]:
    """Build one structured-extraction case in both languages."""
    projects = build_projects(rng, project_count(LENGTH_TIERS[tier]))
    active = [projects[i] for i in sorted(rng.sample(range(len(projects)), 4))]
    for project in active:
        project["status"] = "active"
    expected = list(active)
    rules = ["budget_order" if case_type == "ordering" else "document_order"]
    constraints = ["valid_json", "exclude_inactive_projects", "preserve_exact_values"]
    excluded_city = None

    if case_type == "exception":
        excluded = rng.choice(active)
        excluded_city = excluded["city"]
        for project in active:
            if project is not excluded:
                project["city"] = rng.choice([c for c in CITIES if c != excluded_city])
        expected = [project for project in active if project is not excluded]
        rules.append("exception")
        constraints.append("exclude_city")
    elif case_type == "missing_field":
        rng.choice(active)["budget"] = None
        rules.append("missing")
        constraints.append("null_for_missing_budget")
    elif case_type == "ordering":
        expected.sort(key=lambda project: project["budget"], reverse=True)
        constraints.append("sort_by_budget_descending")
    elif case_type == "correction":
        rng.choice(active)["corrected_budget"] = unused_budget(rng, projects)
        rules.append("corrected")
        constraints.append("use_corrected_budget")

    records = []
    for index, language in enumerate(LANGUAGES):
        text = TEXT[language]
        city = excluded_city[index] if excluded_city else ""
        records.append({
            "task_type": "structured_extraction",
            "context": render_context(projects, language),
            "question": " ".join([text["extract"], *(text[r].format(city=city) for r in rules)]),
            "expected": {"projects": [
                {
                    "name": project["name"][index],
                    "manager": project["manager"][index],
                    "budget_thousand_uah": project["corrected_budget"] or project["budget"],
                }
                for project in expected
            ]},
            "constraints": constraints,
            "language": language,
        })
    city = excluded_city[0] if excluded_city else ""
    records[0]["ideal_translation"] = {
        "context": render_context(projects, "en", "uk"),
        "question": " ".join(
            [TEXT["en"]["extract"], *(TEXT["en"][r].format(city=city) for r in rules)]
        ),
    }
    return records


def generate(kind: str, repeats: int, seed: int) -> list[dict[str, Any]]:
    """Generate all cases; the first repeat of each cell is the dev split."""
    records = []
    for case_type in QA_TYPES if kind == "qa" else EXTRACTION_TYPES:
        for tier in LENGTH_TIERS:
            for repeat in range(repeats):
                pair_id = f"long-{kind}-{case_type}-{tier}-{repeat + 1:02d}"
                rng = random.Random(f"{seed}:{pair_id}")
                if kind == "qa":
                    pair = build_qa_case(rng, case_type, tier, POSITIONS[repeat % 3])
                else:
                    pair = build_extraction_case(rng, case_type, tier)
                for record in pair:
                    records.append({
                        "id": f"{pair_id}-{record['language']}",
                        "pair_id": pair_id,
                        "case_type": case_type,
                        "length_tier": tier,
                        "split": "dev" if repeat == 0 else "test",
                        **record,
                    })
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, nargs=2, default=(4, 8), metavar=("QA", "EXTRACTION"),
                        help="Cases per type and length tier.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, default=Path("data/processed"))
    args = parser.parse_args()
    if min(args.repeats) < 1:
        parser.error("--repeats must be positive")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for kind, repeats in zip(("qa", "extraction"), args.repeats, strict=True):
        path = args.output_dir / f"long-{kind}.jsonl"
        records = generate(kind, repeats, args.seed)
        with path.open("w", encoding="utf-8") as output:
            for record in records:
                output.write(json.dumps(record, ensure_ascii=False) + "\n")
        print(f"Wrote {len(records)} records to {path}")


if __name__ == "__main__":
    main()
