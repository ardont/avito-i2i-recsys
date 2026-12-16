# Отчёт о производительности и ресурсах (PERFORMANCE_REPORT.md)

Все замеры зафиксированы в `reports/resource_benchmark.json`, `reports/final_validation.json` и логах расчётов Stage 3.

## 1. Вычислительный сервер (`Windows Server 2022`, `configs/run.json`: 4 потока, 4 ГБ лимит DuckDB)

- **`base_validation` (`requests.parquet`, `31 038` запросов, `B4`):** `46.74 с` (`train 30.53 с`, `infer 1.70 с`), пик RAM **`1 149 МиБ`**.
- **`train5` (`-5d`, `12` бакетов, `110 556` запросов):** `277.09 с` (`train 23.64 с`, `infer 247.23 с`), пик RAM **`1 040 МиБ`**.
- **`dev3` (`-3d`, `48` бакетов, `121 843` запроса):** `473.94 с` (`train 82.65 с`, `infer 367.87 с`), пик RAM **`1 969 МиБ`**.
- **`hold1` (`-1d`, `12` бакетов, `28 571` запрос):** `104.36 с` (`train 20.88 с`, `infer 77.52 с`), пик RAM **`1 354 МиБ`**.
- **`final_validation` (`requests_extra.parquet`, `539 098` запросов, `personal_multi`):** `939.86 с` (`train 102.60 с`, `infer 819.41 с`), пик RAM **`2 278 МиБ`**.

## 2. Ноутбук `note17-2` (`Acer Aspire A317-55P`, 8 ГБ RAM, `configs/run_lowmem.json`: 2 потока, `500 МБ` DuckDB)

- Извлечение `sub4` (`1/4` истории, 12 бакетов) через DuckDB: **`21.8 с`**.
- Оценка `sub4 train5` (`96 445` запросов, `3 880` pos): **`45.6 с`**; `sub4 dev3` (`25 979` запросов, `1 213` pos): **`31.1 с`**; `sub4 val2` (`26 939` запросов, `854` pos): **`27.8 с`**.
- Обучение `CatBoost` на `sub4` (`388k` / `241.7k` строк):
  - `CatBoostClassifier` (10 фичей): **`13.2 с`**
  - `CatBoostClassifier` (25 фичей): **`20.3 с`**
  - `CatBoostRanker YetiRank`: **`62.8 с`**
  - `CatBoostRanker PairLogitPairwise (max_pairs=20)`: **`230.4 с`**
- Нарезка полного датасета (`partition()`, 48 бакетов в DuckDB при `memory_limit='500MB'`): **`45.1 с`**.
- Полный инференс `requests.parquet` (`31 038` запросов, `strict_fill`, `48/48` бакетов) + DuckDB-валидация (`AVITO_ATTEMPTS/02`): **`223.88 с`** (`3 мин 44 с`).
