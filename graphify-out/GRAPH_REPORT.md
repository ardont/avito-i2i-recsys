# Graph Report - тестовое рекомендашки авито  (2026-12-16)

## Corpus Check
- 67 files · ~27,735 words
- Verdict: corpus is large enough that graph structure adds value.

## Summary
- 200 nodes · 329 edges · 25 communities (12 shown, 12 thin omitted)
- Extraction: 99% EXTRACTED · 1% INFERRED · 0% AMBIGUOUS · INFERRED: 2 edges (avg confidence: 0.85)
- Token cost: 0 input · 0 output

## Graph Freshness
- Built from commit: `d4f54076`
- Run `git rev-parse HEAD` and compare to check if the graph is stale.
- Run `graphify update .` after code changes (no API cost).

## Community Hubs (Navigation)
- contacts.py
- pipeline.py
- Avito I2I · первичный анализ
- segment
- score
- README.md
- run.py
- summarize.py
- AGENTS.md
- Понятное объяснение модели и алгоритмов (MODEL_EXPLANATION.md)
- check.py
- Отчёт о валидации и статистической проверке (`VALIDATION_REPORT.md`)
- windows.md
- sample.py
- smoke.py
- 2. Предлагаемая архитектура для Production в Авито
- START_HERE — Навигация по итоговому пакету Avito I2I (Stage 4)
- План дальнейших улучшений (`NEXT_STEPS.md`)
- Первичный анализ данных (EDA_REPORT.md)
- extract_subsets.py
- CONTINUE_PROMPT.md
- behavioral_research.md
- STAGE_2_SUMMARY.md
- validation_design.md

## God Nodes (most connected - your core abstractions)
1. `score()` - 26 edges
2. `segment()` - 14 edges
3. `fuse()` - 14 edges
4. `fold()` - 14 edges
5. `personal()` - 12 edges
6. `eval_fold()` - 11 edges
7. `eval_fold()` - 11 edges
8. `eval_seed_modes()` - 11 edges
9. `multi()` - 11 edges
10. `admissible()` - 10 edges

## Surprising Connections (you probably didn't know these)
- `get_truth()` --calls--> `fold()`  [EXTRACTED]
  research/run_exp_d.py → src/validation/__init__.py
- `segment()` --calls--> `validate_row()`  [EXTRACTED]
  pipeline.py → src/inference/__init__.py
- `segment()` --calls--> `score()`  [EXTRACTED]
  pipeline.py → src/metrics/__init__.py
- `bucket()` --calls--> `fold()`  [EXTRACTED]
  pipeline.py → src/validation/__init__.py
- `evaluate()` --calls--> `score()`  [EXTRACTED]
  rank.py → src/metrics/__init__.py

## Import Cycles
- None detected.

## Communities (25 total, 12 thin omitted)

### Community 0 - "contacts.py"
Cohesion: 0.43
Nodes (5): Measure prior signals for last-day contacts, independent of the test cohort., research(), audit(), batches(), Run from the project root after extracting public_dataset.zip.

### Community 1 - "pipeline.py"
Cohesion: 0.11
Nodes (26): bucket(), cache_signature(), complete(), configured_choice(), _data_sig(), main(), mapping(), monitor() (+18 more)

### Community 2 - "Avito I2I · первичный анализ"
Cohesion: 0.40
Nodes (4): Avito I2I · первичный анализ, Данные и контроль качества, Кандидаты на основных запросах, Поведение и временная проверка

### Community 3 - "segment"
Cohesion: 0.29
Nodes (18): segment(), eval_fold(), score_dict(), eval_fold(), score_dict(), eval_seed_modes(), main(), Stage 4 Verification (P1 + P5) per exact (m, r) segment: 1. Full-truth… (+10 more)

### Community 4 - "score"
Cohesion: 0.13
Nodes (9): eval_cached_fold(), eval_ensemble(), eval_scores(), get_truth(), eval_ens_dict(), eval_scores(), eval_df_preds(), score() (+1 more)

### Community 5 - "README.md"
Cohesion: 0.06
Nodes (24): Архитектура проекта Avito I2I, Роли файлов, Схема модулей и потока данных, Артефакты и попытки (не перезаписаны), Передача проекта (`HANDOFF.md` — обновлено после Stage 4), Проверочные команды, Текущее состояние проекта, Что закрыто в Stage 3 и Stage 4 (аудит `P0–P6`) (+16 more)

### Community 9 - "Понятное объяснение модели и алгоритмов (MODEL_EXPLANATION.md)"
Cohesion: 0.15
Nodes (13): 1. Какую задачу решает система, 2. Как устроен датасет (`eda.py`, `reports/audit.json`), 3. Как формируется обучающий и валидационный таргет (`src/validation/__init__.py`, `fold()`), 4. Почему используется временная валидация, а не случайное разбиение, 5. Как работают алгоритмы (с числовыми примерами и ссылками на код), 6. Метрики (`src/metrics/__init__.py`, `score()`), 7. Защита от утечек и масштабирование, Baseline `B4` (`pipeline.py`, `src/retrieval/__init__.py`) (+5 more)

### Community 11 - "Отчёт о валидации и статистической проверке (`VALIDATION_REPORT.md`)"
Cohesion: 0.25
Nodes (8): 1. Статус срезов (прозрачность отбора), 2. Разделение двух протоколов подсчёта метрик (`P5`), 3. Полная сводка Stage 3–4 на `sub4` (`12` из `48` бакетов, протокол `full-truth`), 4. Paired Bootstrap по покупателям (`user_id`, 2 000 выборок, `full-truth`), 5. Влияние исправления `P1` (`seed selection`, `reports/seed_selection_comparison.json`), 6. Исходные полные прогоны Stage 2 (`reports/experiments.csv`), Отчёт о валидации и статистической проверке (`VALIDATION_REPORT.md`), По 4 временным срезам (позитивные запросы / все запросы)

### Community 16 - "2. Предлагаемая архитектура для Production в Авито"
Cohesion: 0.29
Nodes (6): 1. Реализованные оффлайн-компоненты (текущий код), 2. Предлагаемая архитектура для Production в Авито, Online-обслуживание запроса `(user_id, anchor_item_id)`, Production Design — Avito I2I RecSys, Масштабирование, мониторинг и A/B-тестирование, Пакетное построение и инкрементальное обновление

### Community 17 - "START_HERE — Навигация по итоговому пакету Avito I2I (Stage 4)"
Cohesion: 0.33
Nodes (5): 1. Какой файл отправлять на Stepik (и почему), 2. Что загружать в GitHub (если примешь решение публиковать), 3. Как самостоятельно запускать проект с нуля, 4. Какие документы читать для понимания ML-части, START_HERE — Навигация по итоговому пакету Avito I2I (Stage 4)

### Community 18 - "План дальнейших улучшений (`NEXT_STEPS.md`)"
Cohesion: 0.40
Nodes (4): 1. Полное 48-бакетное переобучение и проверка `strict_fill` vs `YetiRank`-хвост (на 64 ГБ сервере), 2. Расширение графа до Top-200 при переранжировании хвоста, 3. Онлайн-подготовка перед продакшеном, План дальнейших улучшений (`NEXT_STEPS.md`)

### Community 19 - "Первичный анализ данных (EDA_REPORT.md)"
Cohesion: 0.50
Nodes (3): 1. Объём и целостность данных, 2. Поведенческие закономерности на запросах, Первичный анализ данных (EDA_REPORT.md)

## Knowledge Gaps
- **57 isolated node(s):** `Avito I2I`, `Схема модулей и потока данных`, `Роли файлов`, `Промпт для продолжения работы (`CONTINUE_PROMPT.md`)`, `Текущее состояние проекта` (+52 more)
  These have ≤1 connection - possible missing edges or undocumented components. (Counts symbols only; 95 node(s) total have ≤1 connection when file, concept and rationale nodes are included.)
- **12 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `score()` connect `score` to `pipeline.py`, `segment`?**
  _High betweenness centrality (0.072) - this node is a cross-community bridge._
- **Why does `Понятное объяснение модели и алгоритмов (MODEL_EXPLANATION.md)` connect `Понятное объяснение модели и алгоритмов (MODEL_EXPLANATION.md)` to `README.md`?**
  _High betweenness centrality (0.027) - this node is a cross-community bridge._
- **Why does `Отчёт о валидации и статистической проверке (`VALIDATION_REPORT.md`)` connect `Отчёт о валидации и статистической проверке (`VALIDATION_REPORT.md`)` to `README.md`?**
  _High betweenness centrality (0.017) - this node is a cross-community bridge._
- **What connects `Avito I2I`, `Схема модулей и потока данных`, `Роли файлов` to the rest of the system?**
  _57 weakly-connected nodes found - possible documentation gaps or missing edges._
- **Should `pipeline.py` be split into smaller, more focused modules?**
  _Cohesion score 0.11095305832147938 - nodes in this community are weakly interconnected._
- **Should `score` be split into smaller, more focused modules?**
  _Cohesion score 0.13333333333333333 - nodes in this community are weakly interconnected._
- **Should `README.md` be split into smaller, more focused modules?**
  _Cohesion score 0.0625 - nodes in this community are weakly interconnected._