# START_HERE — Навигация по итоговому пакету Avito I2I (Stage 4)

Этот документ на простом русском языке объясняет, какой файл сдавать на Stepik, что загружать в GitHub, как самостоятельно запускать проект и что читать для понимания ML-части.

## 1. Какой файл отправлять на Stepik (и почему)
- **Рекомендуемый финальный файл для сдачи:**
  - `01_SUBMISSION/answer.csv` (копия в `Desktop/AVITO_ATTEMPTS/03/answer.csv` и в репозитории `submission/answer.csv`).
  - Это результат исправленного алгоритма **`strict_fill` (`algo_version = strict_fill_v2`)** после закрытия аудита `P1–P6`.
  - В отличие от Попытки 01 (`personal_multi`) он сохраняет личную историю покупателя строго наверху без вытеснения графовым шумом; в отличие от Попытки 02 (`pre-audit strict_fill`, содержавшей расхождение `seeds` на `344` строках между запуском по `31k` и `539k`), версия **03** формирует графовые семена (`hist[:4]`) строго после фильтрации `pool`/`banned` и даёт **полное совпадение всех `31 038` строк** между независимым прогоном `preview` и полным прогоном `predict` по `539 098` запросам.
- **Полный расширенный файл:** `01_SUBMISSION/answer_extra.csv` (`539 098` строк, `short=13`, согласован с `answer.csv` по той же версии `strict_fill_v2`).
- **Неперезаписанные архивные попытки на рабочем столе:**
  - `Desktop/AVITO_ATTEMPTS/01/answer.csv` — `personal_multi` (Stage 2)
  - `Desktop/AVITO_ATTEMPTS/02/answer.csv` — `strict_fill` (Stage 3, до исправления `P1 seeds`)
  - `Desktop/AVITO_ATTEMPTS/03/answer.csv` — **`strict_fill_v2` (финальная исправленная версия, Stage 4)**

## 2. Что загружать в GitHub (если примешь решение публиковать)
- Папка **`02_REPOSITORY/`** — полностью очищенный репозиторий, готовый к загрузке в GitHub (включает код, конфиги, `src/`, `tests/`, `research/`, `reports/`, `docs`, `.gitignore`; **без** многогигабайтных сырых Parquet, кэшей DuckDB, `.venv`, паролей и логов).
- Сам исходный рабочий репозиторий остаётся локально на ветке `main` и **не опубликован** автоматически.
- Перед открытой публикацией уточни правила курса: разрешено ли выкладывать `submission/answer_extra.csv` (~72 МБ) публично, либо загружай в приватный репозиторий / убери `submission/*.csv`.

## 3. Как самостоятельно запускать проект с нуля
Исходные данные не лежат в Git (`~1.9 ГБ`). Для воспроизведения на чистой машине:
1. Скопируй исходный архив в `bootcamp_w1_2027/public_dataset.zip` (SHA-256: `2cce2d3672be5735bd575e517706a41bd1c4a0e5db941bdfbc18a5268765289c`).
2. Установи окружение:
   ```powershell
   py -3.11 -m venv .venv
   .\.venv\Scripts\python.exe -m pip install -r requirements.txt
   ```
3. Запусти подготовку, тесты и воспроизведение финального `strict_fill`:
   ```powershell
   .\.venv\Scripts\python.exe run.py prepare --config configs/run_lowmem.json
   .\.venv\Scripts\python.exe -m unittest discover -s tests
   .\.venv\Scripts\python.exe tests/smoke.py
   .\.venv\Scripts\python.exe run.py predict --config configs/run_lowmem.json
   .\.venv\Scripts\python.exe run.py check --extra --config configs/run_lowmem.json
   ```
- Профиль **`configs/run_lowmem.json`** — для ноутбука 8 ГБ RAM (`memory_limit="500MB"`, 2 потока).
- Профиль **`configs/run.json`** — для сервера 64 ГБ RAM (`4GB`, 4 потока).
- Команда `run.py predict` без `--choice` автоматически берёт `strict_fill` из `reports/selection.json`, а `run.py resume` сохраняет выбранного победителя без отката к `personal_multi`.

## 4. Какие документы читать для понимания ML-части
1. **Простым языком с числовыми примерами:** `03_RESEARCH/MODEL_EXPLANATION.md`.
2. **Архитектура модулей и интерактивный граф кода:** `02_REPOSITORY/ARCHITECTURE.md` и `05_GRAPHIFY/graph.html`.
3. **Честная статистика валидации, протоколы `full-truth` vs `in_mix` и бутстреп:** `03_RESEARCH/VALIDATION_REPORT.md` и `03_RESEARCH/seed_selection_comparison.json`.
4. **Почему отклонили `CatBoostClassifier` и `PairLogitPairwise`:** `04_AGENT_HANDOFF/RESEARCH_MEMORY.md`.
5. **Как перенести решение в продакшен Авито:** `03_RESEARCH/PRODUCTION_DESIGN.md`.
6. **Как продолжить работу другим AI-агентом:** скопируй промпт из `04_AGENT_HANDOFF/CONTINUE_PROMPT.md`.
