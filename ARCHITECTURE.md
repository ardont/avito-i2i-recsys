# Архитектура проекта Avito I2I

Из `bootcamp_w1_2027/data` читаются Parquet-файлы `catalog.parquet` (`item_id`, `microcat_id`, `region_id`, `location_id`), `history.parquet` (`user_id`, `item_id`, `event_type`, `event_time_offset_us`, `microcat_id`, `location_id`, `region_id`), `requests.parquet` и `requests_extra.parquet`.

## Схема модулей и потока данных

```mermaid
flowchart LR
    RAW["bootcamp_w1_2027/data (*.parquet)"] --> VAL["src/validation/__init__.py: partition(), load_bucket(), fold(), queries()"]
    CFG["configs/run.json & run_lowmem.json"] --> RUN["run.py: execute() CLI"]
    RUN --> PIPE["pipeline.py: main(), run(), bucket(), segment(), cache_signature()"]
    VAL --> PIPE
    PIPE --> RET["src/retrieval/__init__.py: popularity(), personal(), graph(), multi(), fuse(), intent()"]
    RET --> PIPE
    PIPE --> MET["src/metrics/__init__.py: score(), NAMES"]
    PIPE --> RANK["rank.py: fit(), load(), evaluate()"]
    RANK --> MET
    PIPE --> INF["src/inference/__init__.py: admissible(), validate_row(), publish()"]
    INF --> SUB["submission/answer.csv & answer_extra.csv"]
    SUB --> CHK["check.py: streaming DuckDB проверка"]
    RAW --> CHK
    PIPE --> REP["reports/*.json"]
    REP --> SUM["summarize.py -> experiments.csv, candidate_recall.csv"]
```

## Роли файлов

- `run.py` — CLI с поддержкой `--config`, `--choice`, `--extra`, `--reselect` и режимами `prepare`, `baseline`, `validation`, `candidates`, `train`, `preview`, `predict`, `check`, `status`, `resume`.
- `src/validation/__init__.py` — нарезка `history`/`catalog` на 48 сегментных бакетов `bucket=0..47` через DuckDB (`partition()`), временная изоляция `fold()`, чтение бакетов `load_bucket()`.
- `src/retrieval/__init__.py` — спрос `popularity()`, история покупателя `personal()`, 3-канальный поведенческий граф за 14 дней `graph()`, многоопорное расширение `multi()`, ранговое смешивание `fuse()` и личный скор `intent()`.
- `pipeline.py` — оркестрация бакетов (`bucket()`, `segment()`), унифицированный отбор `select_graph_seeds()` по отфильтрованной истории (`hist[:4]` / `hist[:19]`), выбор победителя `select_winner()` с учётом `strict_fill`, контроль кэша через `run_meta.json` и `cache_meta.json` (`cache_signature()`, `complete()`), публикация `answer.csv` и `answer_extra.csv`.
- `rank.py` — обучение и оценка `CatBoostClassifier` на 10 признаках без ID (`FIELDS`).
- `src/metrics/__init__.py` — расчёт `NDCG@10`, `Oracle NDCG@10`, `HitRate@10`, `Coverage`, `Recall@K`.
- `src/inference/__init__.py` — фильтрация (`admissible()`), строгая проверка инвариантов строки (`validate_row()`), атомарная запись и верификация CSV (`publish()`).
- `check.py` — независимая потоковая DuckDB-проверка `answer.csv` и `answer_extra.csv` против сырых Parquet, включая короткие списки и точное совпадение общих `request_id`.
- `research/` — воспроизводимые скрипты Stage 3 & Stage 4 на `sub16`/`sub4` (`extract_subsets.py`, `run_abc.py`, `sub4_exp.py`, `sub4_exp_d.py`, `sub4_val2.py`, `check_ae_boot.py`, `check_boot_d2_d5.py`, `sub4_full_truth_boot.py`).
- `tests/` — модульные и регрессионные тесты метрик, временной изоляции, порядка `strict_fill`, батч-инвариантности (`P1`), сохранения выбора (`P2`), инвалидации кэша (`P3`) и сквозного CLI (`tests/smoke.py`).
