"""Generate logic, math, abstract and programming tasks with computed answers.

Unlike retrieval, almost every statement of these tasks matters, so they show where prompt
compression stops paying off. Logic answers are proved unique by enumeration, and code
answers come from running the generated code. Records are Ukrainian; the same task in
English is stored as the ideal translation.
"""

from __future__ import annotations

import argparse
import itertools
import json
import random
from collections.abc import Callable
from pathlib import Path
from typing import Any

YES, NO, UNKNOWN = 1, 2, 3
Pair = tuple[str, str]  # The same text in Ukrainian and English.
FILLER: list[Pair] = [
    ("Умову перевірили двоє людей.", "Two people checked the conditions."),
    ("Записи зроблено в хронологічному порядку.", "The notes were made in chronological order."),
    ("Додаткових матеріалів до завдання немає.", "There are no additional materials for the task."),
    ("Результат потрібен для короткого звіту.", "The result is needed for a short report."),
    ("Цей опис склали заздалегідь.", "This description was prepared in advance."),
]
# With "a brief solution" models described a plan in English but calculated in Ukrainian,
# and "all intermediate results" made them write past the limit, so both are avoided.
REASON: Pair = (
    (
        " Поверни лише JSON-об'єкт із двома полями в такому порядку: reason - короткі "
        "обчислення або висновки крок за кроком, не більше 60 слів; answer - "
    ),
    (
        " Return only a JSON object with two fields in this order: reason - short step-by-step "
        "calculations or deductions, no more than 60 words; answer - "
    ),
)
NUMBER: Pair = ("лише число.", "only the number.")
OPTION: Pair = ("лише номер варіанта.", "only the number of the option.")
LETTERS: Pair = ("лише рядок літер.", "only the string of letters.")
TRUTH_OPTIONS: Pair = (
    " Варіанти: 1 - так; 2 - ні; 3 - неможливо визначити.",
    " Options: 1 - yes; 2 - no; 3 - cannot be determined.",
)


def case(statements: list[Pair], question: Pair, form: Pair, answer: Any,
         code: str | None = None) -> dict[str, Any]:
    """Assemble one task from bilingual statements."""
    texts = []
    for index in range(2):
        context = " ".join(statement[index] for statement in statements)
        if code:
            context += f"\n```python\n{code}\n```"
        texts.append({"context": context, "question": question[index] + REASON[index] + form[index]})
    return {**texts[0], "ideal_translation": texts[1], "expected": {"answer": answer}}


def with_filler(rng: random.Random, statements: list[Pair], count: int = 2) -> list[Pair]:
    """Insert neutral sentences after the introduction, as ordinary wordy text has."""
    result = list(statements)
    for sentence in rng.sample(FILLER, count):
        result.insert(rng.randint(1, len(result)), sentence)
    return result


# --- Logic ---

STATES = [  # (true statement, false statement)
    (("горить зелена лампа", "the green lamp is on"),
     ("зелена лампа не горить", "the green lamp is not on")),
    (("працює насос", "the pump is running"), ("насос не працює", "the pump is not running")),
    (("клапан відкритий", "the valve is open"), ("клапан не відкритий", "the valve is not open")),
    (("вентилятор увімкнений", "the fan is on"),
     ("вентилятор не увімкнений", "the fan is not on")),
    (("двері заблоковані", "the door is locked"),
     ("двері не заблоковані", "the door is not locked")),
    (("лунає сигнал", "the alarm is sounding"),
     ("сигнал не лунає", "the alarm is not sounding")),
    (("конвеєр зупинений", "the conveyor is stopped"),
     ("конвеєр не зупинений", "the conveyor is not stopped")),
]


def entailed(models: list[Any], holds: Callable[[Any], bool]) -> int:
    """Return whether a statement is true in all, none or some of the possible models."""
    values = {holds(model) for model in models}
    return UNKNOWN if len(values) != 1 else YES if values.pop() else NO


def implication_chain(rng: random.Random, repeat: int) -> dict[str, Any]:
    states = rng.sample(STATES, 6)
    a, b, c, d, e, f = range(6)
    rules = [(a, b), (b, c), (c, d), (e, f)]
    outcome = (YES, NO, UNKNOWN)[repeat % 3]
    fact, value, asked = {YES: (a, True, d), NO: (d, False, a), UNKNOWN: (d, True, a)}[outcome]
    models = [
        m for m in itertools.product((False, True), repeat=6)
        if all(not m[x] or m[y] for x, y in rules) and m[fact] == value
    ]
    if entailed(models, lambda m: m[asked]) != outcome:
        raise AssertionError("implication chain has another answer")
    rng.shuffle(rules)
    statements = [("У цеху діють такі правила.", "The workshop follows these rules.")]
    statements += [
        (f"Якщо {states[x][0][0]}, то {states[y][0][0]}.",
         f"If {states[x][0][1]}, then {states[y][0][1]}.") for x, y in rules
    ]
    known = states[fact][0 if value else 1]
    statements.append((f"Зараз відомо, що {known[0]}.", f"It is now known that {known[1]}."))
    query = states[asked][0]
    return case(with_filler(rng, statements), (
        f"Чи правда, що зараз {query[0]}?" + TRUTH_OPTIONS[0],
        f"Is it true that now {query[1]}?" + TRUTH_OPTIONS[1],
    ), OPTION, outcome)


TEAMS = [("Сокіл", "Falcon"), ("Вітер", "Wind"), ("Маяк", "Lighthouse"), ("Граніт", "Granite"),
         ("Хвиля", "Wave"), ("Іскра", "Spark"), ("Обрій", "Horizon")]


def unique_clues(rng: random.Random, clues: list[tuple[Pair, Callable[[Any], bool]]],
                 worlds: list[Any], truth: Any) -> list[Pair]:
    """Choose true clues that leave one possible world, dropping the redundant ones."""
    true = [clue for clue in clues if clue[1](truth)]
    rng.shuffle(true)
    chosen: list[Any] = []
    left = worlds
    for clue in true:
        smaller = [world for world in left if clue[1](world)]
        if len(smaller) < len(left):
            chosen.append(clue)
            left = smaller
        if len(left) == 1:
            break
    for clue in list(chosen):
        rest = [other for other in chosen if other is not clue]
        if sum(all(other[1](world) for other in rest) for world in worlds) == 1:
            chosen = rest
    if [w for w in worlds if all(clue[1](w) for clue in chosen)] != [truth]:
        raise AssertionError("clues do not give a unique answer")
    return [text for text, _ in chosen]


def ordering(rng: random.Random, _: int) -> dict[str, Any]:
    teams = rng.sample(TEAMS, 5)
    worlds = list(itertools.permutations(range(5)))  # worlds[...][team] is its place from 0
    truth = rng.choice(worlds)
    clues = []
    for x, y in itertools.permutations(range(5), 2):
        clues.append(((
            f"Команда «{teams[x][0]}» фінішувала раніше, ніж команда «{teams[y][0]}».",
            f'Team "{teams[x][1]}" finished earlier than team "{teams[y][1]}".',
        ), lambda w, x=x, y=y: w[x] < w[y]))
        clues.append(((
            f"Команда «{teams[x][0]}» фінішувала одразу після команди «{teams[y][0]}».",
            f'Team "{teams[x][1]}" finished immediately after team "{teams[y][1]}".',
        ), lambda w, x=x, y=y: w[x] == w[y] + 1))
    chosen = unique_clues(rng, clues, worlds, truth)
    asked = rng.randrange(5)
    names = [", ".join(f"«{t[0]}»" for t in teams), ", ".join(f'"{t[1]}"' for t in teams)]
    intro = (f"У перегонах брали участь п'ять команд: {names[0]}. Нічиїх не було.",
             f"Five teams took part in the race: {names[1]}. There were no ties.")
    return case(with_filler(rng, [intro, *chosen]), (
        f"Яке місце посіла команда «{teams[asked][0]}»?",
        f'What place did team "{teams[asked][1]}" take?',
    ), NUMBER, truth[asked] + 1)


BOXES = [("червона", "червоній", "red"), ("синя", "синій", "blue"),
         ("зелена", "зеленій", "green"), ("жовта", "жовтій", "yellow")]


def one_true_label(rng: random.Random, _: int) -> dict[str, Any]:
    while True:
        boxes = rng.sample(BOXES, 4)
        labels = [(rng.randrange(4), rng.random() < 0.5) for _ in boxes]
        possible = [
            prize for prize in range(4)
            if sum((target == prize) == positive for target, positive in labels) == 1
        ]
        if len(possible) == 1 and len(set(labels)) == 4:
            break
    statements = [("Приз лежить рівно в одній із чотирьох скриньок. На кожній є напис.",
                   "The prize is in exactly one of four boxes. Each box has a label.")]
    for box, (target, positive) in zip(boxes, labels, strict=True):
        there = boxes[target]
        statements.append((
            f"На {box[1]} скриньці написано: приз {'у' if positive else 'не в'} {there[1]} скриньці.",
            (f"The label on the {box[2]} box says: the prize is {'' if positive else 'not '}"
            f"in the {there[2]} box."),
        ))
    statements.append(("Рівно один із цих написів правдивий, решта хибні.",
                       "Exactly one of these labels is true, and the others are false."))
    options = ["; ".join(f"{n} - {box[i]}" for n, box in enumerate(boxes, 1)) for i in (0, 2)]
    return case(with_filler(rng, statements), (
        f"У якій скриньці лежить приз? Варіанти: {options[0]}.",
        f"Which box holds the prize? Options: {options[1]}.",
    ), OPTION, possible[0] + 1)


PEOPLE = [("Олена", "Olena"), ("Тарас", "Taras"), ("Ірина", "Iryna"), ("Богдан", "Bohdan"),
          ("Софія", "Sofiia"), ("Максим", "Maksym")]
CLUBS = [("Шахи", "Chess"), ("Театр", "Theatre"), ("Робототехніка", "Robotics"),
         ("Музика", "Music"), ("Хімія", "Chemistry"), ("Фото", "Photo")]


def assignment(rng: random.Random, _: int) -> dict[str, Any]:
    people, clubs = rng.sample(PEOPLE, 4), rng.sample(CLUBS, 4)
    worlds = list(itertools.permutations(range(4)))
    truth = rng.choice(worlds)
    clues = []
    for x, club in itertools.product(range(4), repeat=2):
        clues.append(((
            f"Учасник на ім'я {people[x][0]} не відвідує гурток «{clubs[club][0]}».",
            f'The participant named {people[x][1]} does not attend the "{clubs[club][1]}" club.',
        ), lambda w, x=x, club=club: w[x] != club))
    for (x, y), club in itertools.product(itertools.combinations(range(4), 2), range(4)):
        clues.append(((
            f"Гурток «{clubs[club][0]}» відвідує або {people[x][0]}, або {people[y][0]}.",
            f'The "{clubs[club][1]}" club is attended by either {people[x][1]} or {people[y][1]}.',
        ), lambda w, x=x, y=y, club=club: club in (w[x], w[y])))
    chosen = unique_clues(rng, clues, worlds, truth)
    names = [", ".join(p[i] for p in people) for i in range(2)]
    titles = [", ".join(f"«{c[0]}»" for c in clubs), ", ".join(f'"{c[1]}"' for c in clubs)]
    options = ["; ".join(f"{n} - {c[i]}" for n, c in enumerate(clubs, 1)) for i in range(2)]
    asked = rng.randrange(4)
    intro = (
        (f"Є четверо учасників: {names[0]}. Є чотири гуртки: {titles[0]}. "
        "Кожен відвідує рівно один гурток, і всі гуртки різні."),
        (f"There are four participants: {names[1]}. There are four clubs: {titles[1]}. "
        "Each attends exactly one club, and all the clubs are different."),
    )
    return case(with_filler(rng, [intro, *chosen]), (
        f"Який гурток відвідує {people[asked][0]}? Варіанти: {options[0]}.",
        f"Which club does {people[asked][1]} attend? Options: {options[1]}.",
    ), OPTION, truth[asked] + 1)


ATTRIBUTES = [  # (with it, they have it, does not have it) and the same in English
    (("із синьою наліпкою", "мають синю наліпку", "не має синьої наліпки"),
     ("with a blue label", "have a blue label", "has a blue label")),
    (("із замком", "мають замок", "не має замка"), ("with a lock", "have a lock", "has a lock")),
    (("з металевим дном", "мають металеве дно", "не має металевого дна"),
     ("with a metal bottom", "have a metal bottom", "has a metal bottom")),
    (("з ручкою", "мають ручку", "не має ручки"),
     ("with a handle", "have a handle", "has a handle")),
]


def quantifiers(rng: random.Random, repeat: int) -> dict[str, Any]:
    """Ask whether a statement about all or no boxes follows from three other statements."""
    # A model is the set of attribute combinations that occur, stored as a bit mask.
    members = [sum(1 << kind for kind in range(16) if kind >> a & 1) for a in range(4)]
    models = [m for m in range(1, 1 << 16) if all(m & member for member in members)]
    checks = {
        "all": lambda m, x, y: not m & members[x] & ~members[y],
        "no": lambda m, x, y: not m & members[x] & members[y],
        "some": lambda m, x, y: bool(m & members[x] & members[y]),
    }
    outcome = (YES, NO, UNKNOWN)[repeat % 3]
    while True:
        attributes = rng.sample(ATTRIBUTES, 4)
        a, b, c, d = rng.sample(range(4), 4)
        premises = [(rng.choice(("all", "no", "some")), a, b), ("all", b, c),
                    (rng.choice(("all", "no", "some")), c, d)]
        asked = (rng.choice(("all", "no")), *rng.sample((a, b, c, d), 2))
        left = [m for m in models if all(checks[k](m, x, y) for k, x, y in premises)]
        direct = {(x, y) for _, x, y in premises} | {(y, x) for _, x, y in premises}
        if left and asked[1:] not in direct and entailed(
                left, lambda m, q=asked: checks[q[0]](m, *q[1:])) == outcome:
            break

    def text(kind: str, x: int, y: int) -> Pair:
        (with_uk, _, _), (with_en, _, _) = attributes[x]
        (_, have_uk, lacks_uk), (_, have_en, has_en) = attributes[y]
        return {
            "all": (f"усі коробки {with_uk} {have_uk}", f"all boxes {with_en} {have_en}"),
            "no": (f"жодна коробка {with_uk} {lacks_uk}", f"no box {with_en} {has_en}"),
            "some": (f"деякі коробки {with_uk} {have_uk}", f"some boxes {with_en} {have_en}"),
        }[kind]

    rng.shuffle(premises)
    listed = [", ".join(attribute[i][0] for attribute in attributes) for i in range(2)]
    statements = [(f"На складі є коробки: {listed[0]}. Одна коробка може мати кілька ознак.",
                   f"The warehouse has boxes: {listed[1]}. One box can have several features.")]
    for premise in premises:
        uk, en = text(*premise)
        statements.append((uk[0].upper() + uk[1:] + ".", en[0].upper() + en[1:] + "."))
    uk, en = text(*asked)
    return case(with_filler(rng, statements), (
        f"Чи правда, що {uk}?" + TRUTH_OPTIONS[0], f"Is it true that {en}?" + TRUTH_OPTIONS[1],
    ), OPTION, outcome)


# --- Math ---

def shopping(rng: random.Random, _: int) -> dict[str, Any]:
    pens, books = rng.randint(3, 9), rng.randint(2, 6)
    pen, book = rng.randint(12, 38), rng.randint(45, 95)
    total = pens * pen + books * book
    paid = (total // 100 + rng.randint(1, 3)) * 100
    return case(with_filler(rng, [
        ("Учитель купує приладдя для класу.", "A teacher is buying supplies for the class."),
        (f"Одна ручка коштує {pen} грн, а один зошит коштує {book} грн.",
         f"One pen costs {pen} UAH, and one notebook costs {book} UAH."),
        (f"Кількість потрібних ручок - {pens}, а зошитів - {books}.",
         f"The class needs {pens} pens and {books} notebooks."),
        (f"На касі учитель дає {paid} грн.", f"At the checkout the teacher pays {paid} UAH."),
    ]), ("Скільки гривень решти має отримати учитель?",
         "How many UAH of change should the teacher receive?"), NUMBER, paid - total)


def percentages(rng: random.Random, _: int) -> dict[str, Any]:
    while True:
        price, up, down = rng.randrange(400, 3000, 100), rng.choice((10, 20, 25, 30, 50)), \
            rng.choice((5, 10, 15, 20, 30))
        if price * (100 + up) * (100 - down) % 10000 == 0 and up != down:
            break
    delivery = rng.randrange(40, 160, 10)
    answer = price * (100 + up) * (100 - down) // 10000 + delivery
    return case(with_filler(rng, [
        ("Магазин змінював ціну на велосипедний шолом.",
         "A shop changed the price of a bicycle helmet."),
        (f"Спочатку шолом коштував {price} грн.", f"At first the helmet cost {price} UAH."),
        (f"Навесні ціну підвищили на {up} %.", f"In spring the price was raised by {up}%."),
        (f"Восени нову ціну знизили на {down} %.",
         f"In autumn the new price was reduced by {down}%."),
        (f"Доставка коштує ще {delivery} грн, і знижка на неї не діє.",
         f"Delivery costs another {delivery} UAH, and the discount does not apply to it."),
    ]), ("Скільки гривень коштує шолом восени разом із доставкою?",
         "How many UAH does the helmet cost in autumn including delivery?"), NUMBER, answer)


def motion(rng: random.Random, _: int) -> dict[str, Any]:
    first, second, hours, head = (rng.randrange(50, 95, 5), rng.randrange(55, 100, 5),
                                  rng.randint(2, 5), rng.randint(1, 2))
    distance = first * head + (first + second) * hours
    return case(with_filler(rng, [
        ("Два автомобілі їдуть назустріч один одному з різних міст.",
         "Two cars are driving towards each other from different cities."),
        (f"Відстань між містами становить {distance} км.",
         f"The distance between the cities is {distance} km."),
        (f"Перший автомобіль їде зі швидкістю {first} км/год, а другий - {second} км/год.",
         f"The first car drives at {first} km/h, and the second at {second} km/h."),
        (f"Перший автомобіль виїхав на {head} год раніше за другий.",
         f"The first car left {head} h earlier than the second one."),
    ]), ("Через скільки годин після виїзду другого автомобіля вони зустрінуться?",
         "How many hours after the second car leaves will they meet?"), NUMBER, hours)


def proportion(rng: random.Random, _: int) -> dict[str, Any]:
    rate, machines, hours = rng.randint(4, 15), rng.randint(2, 6), rng.randint(2, 6)
    more, longer = machines + rng.randint(1, 5), hours + rng.randint(1, 5)
    broken = rng.randint(1, more - 1)
    return case(with_filler(rng, [
        ("Однакові верстати виготовляють деталі з однаковою швидкістю.",
         "Identical machines make parts at the same rate."),
        ((f"За {hours} год {machines} {'верстати' if machines < 5 else 'верстатів'} разом "
         f"виготовляють таку кількість деталей: {rate * machines * hours}."),
         f"In {hours} h, {machines} machines together make {rate * machines * hours} parts."),
        ((f"Кількість таких самих верстатів у новому цеху - {more}, але {broken} з них "
         f"{'не працює' if broken == 1 else 'не працюють'}."),
         (f"The new workshop has {more} machines of the same kind, but {broken} of them "
         f"{'does' if broken == 1 else 'do'} not work.")),
        (f"Зміна в новому цеху триває {longer} год.",
         f"A shift in the new workshop lasts {longer} h."),
    ]), ("Скільки деталей виготовляє новий цех за одну зміну?",
         "How many parts does the new workshop make in one shift?"),
        NUMBER, rate * (more - broken) * longer)


def extra_data(rng: random.Random, _: int) -> dict[str, Any]:
    while True:
        base = [rng.randrange(60, 260, 10) for _ in range(2)]
        unit = [rng.randint(2, 9) for _ in range(2)]
        used = rng.randrange(20, 90, 5)
        costs = [b + u * used for b, u in zip(base, unit, strict=True)]
        if (base[0] - base[1]) * (unit[0] - unit[1]) < 0 and abs(costs[0] - costs[1]) > 9:
            break
    clients, year = rng.randrange(1200, 9000, 100), rng.randint(2008, 2021)
    return case(with_filler(rng, [
        (f"Оператор працює з {year} року і має {clients} клієнтів.",
         f"The operator has been working since {year} and has {clients} customers."),
        (f"За тарифом «Старт» щомісяця платять {base[0]} грн і ще {unit[0]} грн за кожен гігабайт.",
         f'The "Start" plan costs {base[0]} UAH a month plus {unit[0]} UAH for each gigabyte.'),
        (f"За тарифом «Плюс» щомісяця платять {base[1]} грн і ще {unit[1]} грн за кожен гігабайт.",
         f'The "Plus" plan costs {base[1]} UAH a month plus {unit[1]} UAH for each gigabyte.'),
        (f"Клієнт витрачає за місяць такий обсяг: {used} гігабайтів.",
         f"The customer uses {used} gigabytes a month."),
    ]), ("Скільки гривень на місяць заощадить клієнт, якщо обере вигідніший тариф замість іншого?",
         "How many UAH a month will the customer save by choosing the better plan over the other?"),
        NUMBER, abs(costs[0] - costs[1]))


# --- Abstract reasoning ---

def sequence(rng: random.Random, repeat: int) -> dict[str, Any]:
    start = rng.randint(2, 9)
    values = [start]
    if repeat % 3 == 0:  # Differences grow by a constant.
        step, growth = rng.randint(2, 5), rng.randint(2, 4)
        for i in range(6):
            values.append(values[-1] + step + growth * i)
    elif repeat % 3 == 1:  # Two operations take turns.
        plus, times = rng.randint(3, 9), 2
        for i in range(6):
            values.append(values[-1] * times if i % 2 else values[-1] + plus)
    else:  # Double and add.
        plus = rng.randint(1, 5)
        for _ in range(5):
            values.append(values[-1] * 2 + plus)
    shown = ", ".join(map(str, values[:-1]))
    return case(with_filler(rng, [
        ("Прилад виводить числа за сталим правилом.",
         "A device prints numbers following a fixed rule."),
        (f"На екрані вже з'явилися такі числа: {shown}.",
         f"These numbers have already appeared on the screen: {shown}."),
    ]), ("Яке число з'явиться наступним?", "Which number will appear next?"), NUMBER, values[-1])


def new_operation(rng: random.Random, _: int) -> dict[str, Any]:
    left, right, bonus = rng.randint(2, 4), rng.randint(1, 3), rng.randint(1, 9)

    def apply(a: int, b: int) -> int:
        return left * a + right * b + bonus

    x, y, z = (rng.randint(2, 9) for _ in range(3))
    return case(with_filler(rng, [
        ("Для гри придумали нову дію, її позначають символом #.",
         "A new operation was invented for a game; it is written with the symbol #."),
        ((f"Щоб обчислити a # b, перше число множать на {left}, друге множать на {right}, "
         f"результати додають і ще додають {bonus}."),
         (f"To compute a # b, the first number is multiplied by {left}, the second by {right}, "
         f"the results are added, and then {bonus} is added.")),
        ("Дію в дужках виконують першою.", "The operation in brackets is done first."),
    ]), (f"Чому дорівнює ({x} # {y}) # {z}?", f"What is ({x} # {y}) # {z}?"),
        NUMBER, apply(apply(x, y), z))


LETTER_RULES: list[Callable[[str], str]] = [
    lambda s: s[::-1],
    lambda s: s[-1] + s[1:-1] + s[0],
    lambda s: s[1:] + s[0],
    lambda s: s + s[0],
    lambda s: s[0] + s[2:],
    lambda s: s[2:] + s[:2],
]


def letter_rule(rng: random.Random, repeat: int) -> dict[str, Any]:
    rule = LETTER_RULES[repeat % len(LETTER_RULES)]
    words = ["".join(rng.sample("BCDFGHKLMNPRST", 5)) for _ in range(4)]
    statements = [("Шифрувальник змінює кожен рядок літер за одним і тим самим правилом.",
                   "A cipher machine changes every string of letters by the same rule.")]
    statements += [(f"Рядок {word} він перетворює на {rule(word)}.",
                    f"It turns the string {word} into {rule(word)}.") for word in words[:3]]
    return case(with_filler(rng, statements), (
        f"На що він перетворить рядок {words[3]}?", f"What will it turn the string {words[3]} into?",
    ), LETTERS, rule(words[3]))


def number_grid(rng: random.Random, repeat: int) -> dict[str, Any]:
    extra = rng.randint(1, 6)
    combine = [lambda a, b: a + b + extra, lambda a, b: a * b, lambda a, b: 2 * a + b][repeat % 3]
    rows = []
    while len(rows) < 4:
        pair = rng.sample(range(2, 10), 2)
        if pair not in [row[:2] for row in rows]:
            rows.append([*pair, combine(*pair)])
    statements = [(("У таблиці чотири рядки. У кожному рядку третє число отримано з перших двох "
                   "за одним правилом."),
                   ("The table has four rows. In each row the third number comes from the first "
                   "two by the same rule."))]
    ordinals = (("Перший", "first"), ("Другий", "second"), ("Третій", "third"))
    statements += [
        (f"{uk} рядок: {a}, {b}, {c}.", f"The {en} row: {a}, {b}, {c}.")
        for (uk, en), (a, b, c) in zip(ordinals, rows, strict=False)
    ]
    a, b, answer = rows[3]
    statements.append((f"Четвертий рядок починається з чисел {a} і {b}.",
                       f"The fourth row starts with the numbers {a} and {b}."))
    return case(with_filler(rng, statements), (
        "Яке третє число має бути в четвертому рядку?",
        "What must the third number in the fourth row be?",
    ), NUMBER, answer)


def robot(rng: random.Random, _: int) -> dict[str, Any]:
    moves = {(0, 1): 0, (1, 0): 1, (0, -1): 2, (-1, 0): 3}
    directions = list(moves)
    x = y = facing = 0
    statements = [(("Робот стоїть у точці з координатами 0 і 0 та дивиться на північ. "
                   "Рух на схід збільшує першу координату, рух на північ збільшує другу."),
                   ("The robot stands at the point with coordinates 0 and 0 and faces north. "
                   "Moving east increases the first coordinate, moving north the second."))]
    for step in range(4):
        distance = rng.randint(2, 9)
        dx, dy = directions[facing]
        x, y = x + dx * distance, y + dy * distance
        turn = rng.choice((1, -1))
        text = (f"Робот проїжджає вперед на {distance} м", f"The robot moves forward {distance} m")
        if step < 3:
            facing = (facing + turn) % 4
            text = (text[0] + f" і повертає {'праворуч' if turn == 1 else 'ліворуч'}.",
                    text[1] + f" and turns {'right' if turn == 1 else 'left'}.")
        else:
            text = (text[0] + " і зупиняється.", text[1] + " and stops.")
        statements.append(text)
    first = rng.random() < 0.5
    return case(with_filler(rng, statements), (
        f"Якою стала {'перша' if first else 'друга'} координата робота?",
        f"What is the robot's {'first' if first else 'second'} coordinate now?",
    ), NUMBER, x if first else y)


# --- Programming ---

def run_code(code: str) -> Any:
    """Run code that this module wrote and return its variable result."""
    scope: dict[str, Any] = {}
    exec(code, scope)  # noqa: S102 - the code is built in this module
    return scope["result"]


def output_case(rng: random.Random, about: Pair, code: str) -> dict[str, Any]:
    return case(with_filler(rng, [
        about, ("Програму запускають один раз без змін.",
                "The program is run once without changes."),
    ], 1), ("Яке значення матиме змінна result після виконання програми?",
            "What value will the variable result have after the program runs?"),
        NUMBER, run_code(code), code)


def loop_output(rng: random.Random, _: int) -> dict[str, Any]:
    numbers = [rng.randint(2, 19) for _ in range(5)]
    divisor = rng.choice((2, 3))
    return output_case(rng, (
        "Програма переглядає список і накопичує результат.",
        "The program goes through a list and accumulates a result.",
    ), f"numbers = {numbers}\nresult = 0\nfor number in numbers:\n"
       f"    if number % {divisor} == 0:\n        result += number\n"
       f"    else:\n        result -= {rng.randint(1, 3)}")


def branch_output(rng: random.Random, _: int) -> dict[str, Any]:
    low, high = rng.randint(3, 8), rng.randint(12, 20)
    value = rng.choice((low - 1, low, rng.randint(low + 1, high - 1), high, high + 2))
    return output_case(rng, (
        "Функція обирає одну з гілок залежно від вхідного числа.",
        "The function picks one of its branches depending on the input number.",
    ), f"def price(amount):\n    if amount < {low}:\n        return amount * {rng.randint(7, 9)}\n"
       f"    if amount <= {high}:\n        return amount * {rng.randint(4, 6)} + {rng.randint(1, 9)}\n"
       f"    return amount * {rng.randint(2, 3)}\n\nresult = price({value})")


def list_output(rng: random.Random, _: int) -> dict[str, Any]:
    items = rng.sample(range(1, 30), 5)
    return output_case(rng, (
        "Програма змінює список, а потім обчислює одне число.",
        "The program changes a list and then computes one number.",
    ), f"items = {items}\nitems.append({rng.randint(1, 30)})\nitems.pop(0)\n"
       f"items[1] = {rng.randint(1, 30)}\nresult = {rng.choice(('items[-1] + items[0]', 'items[1] + len(items)', 'sum(items[:3])'))}")


BUGS: list[tuple[Pair, list[str], int, str]] = [
    # (specification, correct lines, wrong line number, wrong line)
    (("Функція має повертати суму всіх чисел списку.",
      "The function must return the sum of all numbers in the list."),
     ["def total(values):", "    result = 0", "    for value in values:",
      "        result += value", "    return result"], 4, "        result = value"),
    (("Функція має повертати найбільше число непорожнього списку.",
      "The function must return the largest number in a non-empty list."),
     ["def largest(values):", "    best = values[0]", "    for value in values:",
      "        if value > best:", "            best = value", "    return best"],
     4, "        if value < best:"),
    (("Функція має рахувати, скільки у списку парних чисел.",
      "The function must count how many even numbers are in the list."),
     ["def count_even(values):", "    count = 0", "    for value in values:",
      "        if value % 2 == 0:", "            count += 1", "    return count"],
     4, "        if value % 2 == 1:"),
    (("Функція має повертати середнє арифметичне непорожнього списку.",
      "The function must return the arithmetic mean of a non-empty list."),
     ["def mean(values):", "    total = 0", "    for value in values:",
      "        total += value", "    return total / len(values)"], 5, "    return total"),
    (("Функція має повертати добуток усіх чисел списку.",
      "The function must return the product of all numbers in the list."),
     ["def product(values):", "    result = 1", "    for value in values:",
      "        result *= value", "    return result"], 2, "    result = 0"),
    (("Функція має перевіряти, чи є шукане число у списку.",
      "The function must check whether the wanted number is in the list."),
     ["def contains(values, wanted):", "    for value in values:",
      "        if value == wanted:", "            return True", "    return False"],
     5, "    return True"),
    (("Функція має повертати суму чисел від 1 до n включно.",
      "The function must return the sum of the numbers from 1 to n inclusive."),
     ["def series(n):", "    result = 0", "    for number in range(1, n + 1):",
      "        result += number", "    return result"], 3, "    for number in range(1, n):"),
    (("Функція має повертати список чисел у зворотному порядку.",
      "The function must return the list of numbers in reverse order."),
     ["def reverse(values):", "    result = []", "    for value in values:",
      "        result = [value] + result", "    return result"],
     4, "        result = result + [value]"),
    (("Функція має повертати модуль числа.",
      "The function must return the absolute value of a number."),
     ["def absolute(value):", "    if value < 0:", "        return -value", "    return value"],
     3, "        return value"),
    (("Функція має рахувати, скільки чисел списку більші за межу.",
      "The function must count how many numbers in the list are greater than the limit."),
     ["def count_above(values, limit):", "    count = 0", "    for value in values:",
      "        if value > limit:", "            count += 1", "    return count"],
     5, "            count += value"),
    (("Функція має повертати найменше число непорожнього списку.",
      "The function must return the smallest number in a non-empty list."),
     ["def smallest(values):", "    best = values[0]", "    for value in values:",
      "        if value < best:", "            best = value", "    return best"],
     2, "    best = 0"),
    (("Функція має повертати факторіал числа n.",
      "The function must return the factorial of the number n."),
     ["def factorial(n):", "    result = 1", "    for number in range(2, n + 1):",
      "        result *= number", "    return result"], 4, "        result += number"),
]


def bug_line(rng: random.Random, repeat: int) -> dict[str, Any]:
    specification, lines, wrong, text = BUGS[repeat]
    broken = [text if number == wrong else line for number, line in enumerate(lines, 1)]
    code = "\n".join(f"{line}  # {number}" for number, line in enumerate(broken, 1))
    return case(with_filler(rng, [
        specification, ("В одному рядку коду є помилка. Номер рядка вказано в коментарі.",
                        "One line of the code has a mistake. The line number is in the comment."),
    ], 1), ("У рядку з яким номером помилка?", "What is the number of the line with the mistake?"),
        NUMBER, wrong, code)


SPECIFICATIONS: list[tuple[Pair, list[str]]] = [
    # The first expression matches the specification.
    (("Потрібно вибрати числа, які більші за 10 і парні.",
      "Select the numbers that are greater than 10 and even."),
     ["v > 10 and v % 2 == 0", "v > 10 or v % 2 == 0", "v >= 10 and v % 2 == 0"]),
    (("Потрібно вибрати числа, які не діляться на 3.",
      "Select the numbers that are not divisible by 3."),
     ["v % 3 != 0", "v % 3 == 0", "v % 3 == 1"]),
    (("Потрібно вибрати числа не менші ніж 5 і не більші ніж 20.",
      "Select the numbers no less than 5 and no greater than 20."),
     ["5 <= v <= 20", "5 < v < 20", "v <= 5 or v >= 20"]),
    (("Потрібно вибрати всі числа, крім від'ємних.",
      "Select all numbers except the negative ones."),
     ["v >= 0", "v > 0", "v < 0"]),
    (("Потрібно вибрати числа, які діляться і на 2, і на 5.",
      "Select the numbers that are divisible by both 2 and 5."),
     ["v % 10 == 0", "v % 2 == 0 or v % 5 == 0", "v % 7 == 0"]),
    (("Потрібно вибрати непарні числа, менші за 50.",
      "Select the odd numbers less than 50."),
     ["v % 2 == 1 and v < 50", "v % 2 == 0 and v < 50", "v % 2 == 1 and v > 50"]),
    (("Потрібно вибрати числа, які менші за 5 або більші за 100.",
      "Select the numbers that are less than 5 or greater than 100."),
     ["v < 5 or v > 100", "5 < v < 100", "v < 5 and v > 100"]),
    (("Потрібно вибрати числа, більші за 7, але не 13.",
      "Select the numbers greater than 7, but not 13."),
     ["v > 7 and v != 13", "v > 7 or v != 13", "v > 7 and v == 13"]),
    (("Потрібно вибрати числа, які щонайменше дорівнюють 18.",
      "Select the numbers that are at least 18."),
     ["v >= 18", "v > 18", "v <= 18"]),
    (("Потрібно вибрати числа, квадрат яких не перевищує 100.",
      "Select the numbers whose square does not exceed 100."),
     ["v * v <= 100", "v * 2 <= 100", "v * v > 100"]),
    (("Усі числа невід'ємні. Потрібно вибрати ті, остання цифра яких 3.",
      "All numbers are non-negative. Select those whose last digit is 3."),
     ["v % 10 == 3", "v % 3 == 0", "v // 10 == 3"]),
    (("Потрібно вибрати парні числа, які не діляться на 4.",
      "Select the even numbers that are not divisible by 4."),
     ["v % 4 == 2", "v % 4 == 0", "v % 2 == 0"]),
]


def specification(rng: random.Random, repeat: int) -> dict[str, Any]:
    text, conditions = SPECIFICATIONS[repeat]
    order = rng.sample((1, 2), 2)
    order.insert(repeat % 3, 0)  # Every option number is correct equally often.
    code = "\n\n".join(
        f"def variant_{number}(values):\n    return [v for v in values if {conditions[i]}]"
        for number, i in enumerate(order, 1)
    )
    return case(with_filler(rng, [
        text, ("Є три варіанти функції, і лише один відповідає вимозі.",
               "There are three variants of the function, and only one meets the requirement."),
    ], 1), ("Який варіант правильний? Варіанти: 1, 2 або 3.",
            "Which variant is correct? Options: 1, 2 or 3."),
        OPTION, order.index(0) + 1, code)


DOMAINS: dict[str, dict[str, Callable[[random.Random, int], dict[str, Any]]]] = {
    "logic": {"implication_chain": implication_chain, "ordering": ordering,
              "one_true_label": one_true_label, "assignment": assignment,
              "quantifiers": quantifiers},
    "math": {"shopping": shopping, "percentages": percentages, "motion": motion,
             "proportion": proportion, "extra_data": extra_data},
    "abstract": {"sequence": sequence, "new_operation": new_operation,
                 "letter_rule": letter_rule, "number_grid": number_grid, "robot": robot},
    "code": {"loop_output": loop_output, "branch_output": branch_output,
             "list_output": list_output, "bug_line": bug_line, "specification": specification},
}


def generate(domain: str, repeats: int = 12, dev: int = 3, seed: int = 42) -> list[dict[str, Any]]:
    records, seen = [], set()
    for case_type, build in DOMAINS[domain].items():
        for repeat in range(repeats):
            pair_id = f"{domain}-{case_type}-{repeat + 1:02d}"
            rng = random.Random(f"{seed}:{pair_id}")
            record = build(rng, repeat)
            while record["context"] + record["question"] in seen:
                record = build(rng, repeat)
            seen.add(record["context"] + record["question"])
            records.append({
                "id": f"{pair_id}-uk", "pair_id": pair_id, "case_type": case_type,
                "length_tier": "short", "split": "dev" if repeat < dev else "test",
                "language": "uk", "task_type": "reasoning",
                "constraints": ["valid_json", f"{domain}_{case_type}"], **record,
            })
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--domains", nargs="+", choices=DOMAINS, default=list(DOMAINS))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, default=Path("data/processed"))
    args = parser.parse_args()
    for domain in args.domains:
        records = generate(domain, seed=args.seed)
        path = args.output_dir / f"{domain}-tasks.jsonl"
        with path.open("w", encoding="utf-8") as output:
            for record in records:
                output.write(json.dumps(record, ensure_ascii=False) + "\n")
        print(f"Wrote {len(records)} records to {path}")


if __name__ == "__main__":
    main()
