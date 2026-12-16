# Промпт для продолжения работы (`CONTINUE_PROMPT.md`)

Скопируй и передай этот промпт следующему AI-агенту (Hydrogen, Antigravity или Codex):

```
Продолжай проект Avito I2I RecSys в существующем репозитории. Не создавай проект заново и не перезаписывай AVITO_ATTEMPTS/01, 02, 03 без явной команды.

1. Прочитай файлы в корне: AGENTS.md, STATUS.json, HANDOFF.md, RESEARCH_MEMORY.md, NEXT_STEPS.md, ARCHITECTURE.md, MODEL_EXPLANATION.md, PRODUCTION_DESIGN.md, reports/VALIDATION_REPORT.md.
2. Зафиксированный победитель после Stage 4 — `strict_fill` (`algo_version = strict_fill_v2` в configs/run*.json и reports/selection.json). Исправлены P1 (унифицированный отбор seeds после фильтрации pool/banned), P2 (воспроизведение через run.py predict / resume без отката на personal_multi), P3 (cache_meta.json / run_meta.json), P4 (research/), P5 (разделение full-truth и in_mix), P6 (синхронизация отчётов).
3. Профиль ноутбука note17-2 (8 ГБ RAM): `--config configs/run_lowmem.json` (DuckDB 500MB, 2 потока); сервер 64 ГБ RAM: `--config configs/run.json`.
4. Проверка перед правками:
   py -3.11 -m unittest discover -s tests
   py -3.11 tests/smoke.py
   py -3.11 run.py check --extra --config configs/run_lowmem.json
5. Не публикуй репозиторий в GitHub и не отправляй файлы на Stepik без прямого указания пользователя.
```
