# Передача проекта (`HANDOFF.md` — обновлено после Stage 4)

## Текущее состояние проекта

- **Репозиторий:** `C:\Users\Maxim\Desktop\фокусы\хакатоны\тестовое рекомендашки авито` (ветка `main`, не опубликован в GitHub).
- **Выбранный алгоритм:** **`strict_fill`** (`algo_version = "strict_fill_v2"` в `configs/run.json`, `configs/run_lowmem.json`, `reports/selection.json`).
- **Инфраструктура:** ноутбук `note17-2` (`100.91.228.124`, 8 ГБ RAM, Python 3.11, профиль `configs/run_lowmem.json` — DuckDB `500MB`, 2 потока); резервный сервер 64 ГБ RAM через `configs/run.json`.

## Что закрыто в Stage 3 и Stage 4 (аудит `P0–P6`)

1. **P0 (полный инференс `strict_fill`):** завершён на всех 48/48 бакетах (пред-аудитный чекпоинт зафиксирован коммитом **`c2294cf`** до внесения правок аудита).
2. **P1 (`select_graph_seeds` и батч-инвариантность):**
   - Исправлено расхождение `rows[:20 if valid else 5]` до фильтрации на единый `select_graph_seeds()` (`hist[:4]` после фильтрации `pool` и `banned`, `hist[:19]` только в `mode == "dev"` для `multi20`).
   - Установлена и воспроизведена причина `344` отличий между `02/answer.csv` (`31k`) и `c2294cf submission/answer.csv` (`539k`): потерянный из-за `anchor`/`blocked`/неактивного объявления 6-й элемент истории не попадал в `seeds` при `31k`, но случайно появлялся при `539k`.
   - После фикса `P1` на `sub4` выросли `Recall@100` (`+0.12..+0.17 п.п.`) без изменения `NDCG@10` и с **`0` изменений в Топ-1**; сравнение на реальном инференсе `requests` vs `requests_extra` дало **`0` расхождений на всех `31 038` строках (`EXACT_BYTE_MATCH`)**.
3. **P2 (воспроизводимость из чистого клона):**
   - `run.py resume` и `run.py train` больше не перезаписывают `reports/selection.json` обратно на `personal_multi`; `select_winner()` учитывает `strict_fill`, `B4`, `personal_multi` и `cat`; при `--reselect` выбор обновляется честно.
   - Полный `run.py predict --config configs/run_lowmem.json` **без `--choice`** проверен в чистом локальном `git clone` (`0` предрассчитанных бакетов, `48/48` за `1128.3 с`, пик `1815 МБ`, `check --extra` OK).
4. **P3 (контроль актуальности кэша):** добавлены `run_meta.json` и `cache_meta.json` с `algo_version`, `code_sha256`, `config_hash` (`buckets`, `dev_mod`, `seed`) и `data_sig` входных Parquet.
5. **P4 (`research/`):** все скрипты диагностики и Stage 3–4 исследований сохранены в `research/` (`README.md`, `extract_subsets.py`, `run_abc.py`, `run_exp_d.py`, `sub4_exp.py`, `sub4_exp_d.py`, `sub4_val2.py`, `check_ae_boot.py`, `check_boot_d2_d5.py`, `sub4_full_truth_boot.py`).
6. **P5 & P6 (протоколы валидации и синхронизация):** в `VALIDATION_REPORT.md` и `RESEARCH_MEMORY.md` разделены `full-truth` и `in_mix`, добавлен честный `full-truth` парный бутстреп (`share(Δ > 0)`), обновлены `README.md`, `STATUS.json`, `ARCHITECTURE.md`, `MODEL_EXPLANATION.md`, `PRODUCTION_DESIGN.md`, `START_HERE.md`, `NEXT_STEPS.md`, `CONTINUE_PROMPT.md`.

## Артефакты и попытки (не перезаписаны)

- **Попытка 01 (`personal_multi`, Stage 2):** `Desktop/AVITO_ATTEMPTS/01/answer.csv` (`4 154 394` байт, SHA-256 `32961bd935a70ec8537425328e3b2a6f454a07778dbbcc4a96e549302c5bc3a9`).
- **Попытка 02 (`strict_fill`, Stage 3 до `P1`):** `Desktop/AVITO_ATTEMPTS/02/answer.csv` (`4 153 567` байт, SHA-256 `1cebe0c466067705be1fd26b7e836d03f50b20f837700943807d93021f8cbf1f`).
- **Попытка 03 (`strict_fill_v2`, финал Stage 4 — РЕКОМЕНДУЕТСЯ К СДАЧЕ):** `Desktop/AVITO_ATTEMPTS/03/answer.csv` (`4 153 579` байт, SHA-256 `7c39a8df2cac7f4eaa9978d62dc064764db235b27ce84cb11c6cba53e2d7f89d`) и `submission/answer_extra.csv` (`72 135 587` байт, SHA-256 `b8d451778a715b804ed4addec3a0ada25a8ea063e4087043ef6f0516c1d485cb`).
- **Пакеты:** `Desktop/AVITO_FINAL/` и `Desktop/AVITO_REVIEW_V2.zip`.

## Проверочные команды

```powershell
py -3.11 -m unittest discover -s tests
py -3.11 tests/smoke.py
py -3.11 run.py predict --config configs/run_lowmem.json
py -3.11 run.py check --extra --config configs/run_lowmem.json
```
