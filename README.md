# Ранжирование объявлений

Основное решение — равновесный блендинг двух `CatBoostRanker` с 41 признаком C2: YetiRank и PairLogit. В каждой выдаче объединяются удвоенные средние ранги моделей. Лучший результат на Stepik — **NDCG@10 = 0,29762252**. История экспериментов и ограничения сравнений собраны в [MASTER_PLAN.md](MASTER_PLAN.md).

## Данные и окружение

Нужны Python 3.12+ и [uv](https://docs.astral.sh/uv/). Датасеты не хранятся в Git: скачайте `train.csv.gz` и `test.csv.gz` из материалов задания и положите их в `auxillaries/`:

```text
auxillaries/
├── train.csv.gz
└── test.csv.gz
```

Модели, кеши E5 и файлы прогнозов также не входят в репозиторий. Установите зависимости из корня проекта:

```bash
uv sync --extra semantic
```

C2 включает исходные признаки, относительные признаки выдачи, признаки соответствия текста запроса и заголовка, а также косинусное сходство E5. При первом запуске `intfloat/multilingual-e5-small` загружается с Hugging Face; используется ревизия `614241f622f53c4eeff9890bdc4f31cfecc418b3`, длина текста ограничена 96 токенами. При наличии локальной копии в `.cache/e5` используется она. Расчёт E5 может работать на GPU; промежуточный кеш занимает несколько гигабайт.

## Обучение и прогноз

Команды выполняются из корня проекта. Сначала обучите модели на всех строках train:

```bash
uv run --extra semantic python -m avito_ltr_task.train_best_pair
```

Обучение использует исходные метки `0/1/3`, `depth=6`, `learning_rate=0.05`, `seed=42`, 414 деревьев YetiRank и 328 деревьев PairLogit. Модели сохраняются в `.cache/final_stack3_cat.cbm` и `.cache/final_pairlogit.cbm`. Существующие файлы защищены от перезаписи; для принудительного переобучения добавьте `--force`.

Затем создайте CSV прогнозов и файл для отправки на Stepik:

```bash
uv run --extra semantic python -m avito_ltr_task.final_pair_blend_predict
uv run --extra semantic python -m avito_ltr_task.pack_submission submission-pair-blend.csv --candidates auxillaries/test.csv.gz --output submission-pair-blend-top10.txt
```

Первый модуль создаёт `submission-pair-blend.csv` в порядке строк `test.csv.gz`, второй сверяет прогноз со всеми парами из теста и упаковывает топ-10 в текстовый файл. Шаблон `sample_submission.csv` не требуется. Выходные файлы создаются в корне; занятые имена не перезаписываются.

## Проверки

Запустите тесты на небольших синтетических примерах:

```bash
uv run --extra semantic --with pytest python -m pytest -q src/tests
```

Полное обучение, расчёт эмбеддингов и прогноз по test в проверки не входят.

## Структура проекта

- [src/avito_ltr_task/](src/avito_ltr_task/) — код признаков, обучения, прогноза, метрик и упаковки.
- [src/tests/](src/tests/) — синтетические проверки поведения.
- [src/tools/execute_error_analysis.py](src/tools/execute_error_analysis.py) — выполнение ноутбука анализа ошибок блендинга с сохранением результатов.
- [notebooks/](notebooks/) — ноутбуки экспериментов с CatBoost, LightGBM, XGBoost, блендингом и стекингом.
- [eda/](eda/) — EDA и анализ ошибок блендинга; таблицы по выдачам сохранены в `eda/blend_error_analysis/`.
- [auxillaries/README.md](auxillaries/README.md) — описание признаков и упаковки ответа.
