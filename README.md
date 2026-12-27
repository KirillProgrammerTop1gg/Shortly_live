# Shortly

Дослідження методів стиснення промптів для великих мовних моделей (на прикладі україномовних запитів).

Проєкт порівнює, як стиснення українського запиту впливає на якість відповіді, кількість токенів, час та енергію. За результатами створено **маршрутизатор**: він сам обирає метод для конкретного запиту.

Автор: Горбунов Кірілл Вячеславович. Науковий керівник: Маняченко Олексій Володимирович, вчитель інформатики КЗ «Рішельєвський науковий ліцей».

## Встановлення

Потрібні [uv](https://docs.astral.sh/uv/), Python 3.11+ і відеокарта NVIDIA (для демонстрації вистачає 12 ГБ).

```bash
uv sync --extra dev
uv run python scripts/download_models.py          # перекладач і Qwen3.5 9B
uv run python -m unittest discover -s tests
```

Сервер [llama.cpp](https://github.com/ggml-org/llama.cpp/releases/tag/b13665) (збірка b13665, CUDA) розпакуйте в `models/llama.cpp/`, щоб існував файл `models/llama.cpp/<тека>/llama-server`. Бібліотеки `cudart` покладіть у сусідню теку.

## Демонстрація

```bash
uv run python scripts/demo.py --example mixed
uv run python scripts/demo.py --example uniform --model "Llama 3.2 3B"
uv run python scripts/demo.py --context текст.txt --question "Хто заснував місто?"
```

Програма показує тип завдання й тексту, обраний метод, причину вибору та дві відповіді моделі: на повний запит і на стиснений, з кількістю токенів і часом. Готові приклади: `mixed`, `uniform`, `coherent`, `reasoning`, `conditions`.

## Як працює маршрутизатор

`scripts/prompt_router.py` визначає три речі, а метод бере з таблиці рекомендацій.

| Завдання | Текст | Метод |
|---|---|---|
| один факт | абзаци на різні теми | BM25 з лемами; для повільної або слабкої в українській моделі – нейропереклад + BM25 |
| один факт | багато однотипних описів | BM25 з лемами |
| один факт | зв’язний або короткий | без стиснення; для слабкої моделі – нейропереклад; з `--allow-loss` – BM25 з лемами |
| логіка, математика, код | будь-який | без стиснення; для слабкої моделі – нейропереклад |
| точні умови, списки, рішення | будь-який | без стиснення |

Тип завдання визначає один із трьох класифікаторів (`--classifier`):

- `rules` (типово): правила без нейромережі, частки секунди;
- `llm`: локальна мовна модель;
- `jev`: хмарна модель [Jev](https://docs.typesafe.ai) від TypeSafe AI, потрібна змінна `TYPESAFE_API_KEY`. Запитання й перші 600 символів тексту надсилаються на її сервер. З реальним сервісом цей варіант ще не перевіряли.

На 826 завданнях маршрутизатор залишив 57–77 % токенів і не погіршив достовірно жодної з дев’яти моделей. Таблицю складено за тими самими завданнями, тому це не незалежна перевірка. На 36 нових коротких запитах правила впізнали тип у 23 випадках, Qwen3.5 9B – у 32, але на основному наборі правила точніші.

## Повторити розрахунки без відеокарти

Усі відповіді моделей збережено в архіві, тому таблиці можна перерахувати:

```bash
mkdir -p results && tar -xf data/answers.tar.xz -C results
uv run python scripts/build_report.py             # reports/results.json
uv run python scripts/evaluate_router.py          # reports/router.json, класифікатор rules
```

`build_report.py --judge qwen --output <файл>` рахує ті самі таблиці за оцінками другого судді.

## Повторити експеримент

```bash
uv run python scripts/run_experiments.py --split test --language uk --no-thinking \
    --models models/gguf-qwen3.5/Qwen3.5-9B-Q4_K_M.gguf
```

Команда готує стиснені запити й отримує відповіді; якщо її перервати, вона продовжить з того самого місця. Для 14B додайте `--gpu-layers 40`. Час та енергію вимірюють окремо, коли відеокарта вільна: `sample_resource_prompts.py`, `measure_compressors.py`, `run_llamacpp.py --resources --repeats 3`, `summarize_resources.py`.

## Будова

| Файли в `scripts/` | Призначення |
|---|---|
| `prompt_router.py`, `demo.py`, `evaluate_router.py` | маршрутизатор, демонстрація, перевірка |
| `prepare_prompts.py`, `translate_prompts.py`, `llmlingua_compress.py`, `build_uk_en_dictionary.py` | методи стиснення |
| `run_experiments.py`, `run_llamacpp.py`, `run_common.py`, `download_models.py` | запуск моделей |
| `judge_answers.py`, `score_predictions.py`, `summarize_runs.py`, `build_report.py` | оцінювання й таблиці |
| `measure_compressors.py`, `sample_resource_prompts.py`, `summarize_resources.py`, `gpu_monitor.py` | час та енергія |
| `generate_*_cases.py`, `prepare_*.py`, `ua_squad_corrections.py`, `validate_dataset.py` | набори завдань |

Склад наборів, джерела й ліцензії текстів описано в `data/DATASET.md`. Файли `labels.jsonl` містять оцінки відповідей, які не вирішують правила: їх поставила модель Claude, друга оцінка (`judge`) – від Qwen2.5 14B.
