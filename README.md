# Avito I2I Recommendation System

## Финальная проверенная посылка (Attempt 03 — Stepik Verified)

- **Модель**: `Strict Fill V2` (`algo_version = strict_fill_v2`, `choice = strict_fill`)
- **Попытка**: **#03** (подтверждена на Stepik)
- **Официальная метрика Stepik (`NDCG@10`)**: **`0.15187`**
- **Локальный Git-коммит (с полным `submission/`)**: `f55e2abcc5e39b95379690501fef525ffd6423d6` (тег `submission-03`), документация `d8f2a1227b91faf2c9dc601d51b951c039da73e0` (`KNOWN_LIMITATIONS.md`)
- **GitHub snapshot (`main` / тег `submission-03`)**: чистый code-only слепок (`submission/*.csv` объёмом ~76 МБ не включены в GitHub push из-за ограничения времени/канала ~44 KiB/s перед дедлайном; все предсказания детерминированно воспроизводятся из `bootcamp_w1_2027/public_dataset.zip`)
- **SHA-256 отправленного `answer.csv`**: `7c39a8df2cac7f4eaa9978d62dc064764db235b27ce84cb11c6cba53e2d7f89d` (`4 153 579` байт, `31 038` запросов, `short=1`)
- **SHA-256 `answer_extra.csv`**: `b8d451778a15b804ed4addec3a0ada25a8ea063e4087043ef6f0516c1d485cb` (`72 135 587` байт, `539 098` строк)

### Краткая архитектура `Strict Fill V2`
1. Сегментация событий строго до отсечки `T` по `(microcat_id, region_id)`, фильтрация по активному каталогу и исключение якорного объявления и прошлых контактов (`first_t < T`).
2. Ранжирование личной истории пользователя по формуле `intent` (`views`, `favs`, давность взаимодействия), без вытеснения графовым или популярностным шумом (`strict_fill`).
3. Построение сегментного поведенческого графа за 14 суток (`co`, `msg`, `vf`) по единой детерминированной функции `select_graph_seeds` (`anchor + hist[:4]`) для валидации и инференса.
4. Детерминированное заполнение хвоста до 10 рекомендаций через ранговый RRF-подобный микс `fuse([(ms5, 1.4), (co, 0.8), (nearby, 0.65), (trend, 0.45)])` и строгая пошаговая валидация каждой строки (`check.py --extra`).

### Воспроизведение Попытки 03 с нуля (чистый клон)
Поместите исходный архив в `bootcamp_w1_2027/public_dataset.zip`, затем в PowerShell (Windows 11, Python 3.11):

```powershell
git checkout submission-03
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe run.py prepare --config configs/run_lowmem.json
.\.venv\Scripts\python.exe -u run.py preview --config configs/run_lowmem.json --choice strict_fill
.\.venv\Scripts\python.exe run.py check --config configs/run_lowmem.json
# Полный прогон включая answer_extra.csv (539 098 строк):
.\.venv\Scripts\python.exe -u run.py predict --config configs/run_lowmem.json --choice strict_fill
.\.venv\Scripts\python.exe run.py check --extra --config configs/run_lowmem.json
```

### Экспериментальные ветки (Stage 5 и Stage 6)
- Ветка **`stage5-quality`** (`strict_fill_m4` / `M4_compete_weak1`): даёт конкуренцию слабых единичных просмотров (`favs=0 & views=1 & age>6h`) с графом. На локальных срезах `sub4` улучшила `Strict Fill V2` на **6/6 dev-срезах** (`-1d` +0.00056, `-2d` +0.00109, `-3d` +0.00043, `-4d` +0.00030, `-5d` +0.00001, `-6d` +0.00075), но уступила `-0.00094` на слепом срезе `-7d` (`0.24440` vs `0.24534`). Код и конфиг для воспроизведения: `python -u run.py preview --config configs/run_lowmem.json --choice strict_fill_m4`.
- Ветка **`stage6-contact-prediction`**: `Temporal Contact Graph` (18 строгих временных срезов `C + 24h <= T`), подтвердивший `+1.02 pp Recall@50` (`+154` новых таргетов) на `-3d`. Эксперимент `Stage 6B/6C` (`LogReg + CatBoost + YetiRank + PairLogit`) остановлен перед дедлайном по жёсткому бюджету времени (`0/4` eval-метрик завершены к `21:21 UTC`).

---

# Avito I2I

Для каждого запроса выбираем до десяти активных объявлений той же микрокатегории и региона. Финальный проверенный файл для Stepik — [answer.csv](submission/answer.csv), полный расширенный ответ — [answer_extra.csv](submission/answer_extra.csv), резервный базовый вариант — [baseline.csv](submission/baseline.csv).

## Как воспроизвести

Проверенные среды — Windows 11 (`note17-2`, Python 3.11, 8 ГБ RAM с `--config configs/run_lowmem.json`) и Windows Server 2022 (`64` ГБ RAM с `--config configs/run.json`). Поместите исходный архив как `bootcamp_w1_2027/public_dataset.zip` (данные и кэши не хранятся в репозитории). Для Windows PowerShell:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe run.py prepare --config configs/run_lowmem.json
.\.venv\Scripts\python.exe -u run.py predict --config configs/run_lowmem.json
.\.venv\Scripts\python.exe run.py check --extra --config configs/run_lowmem.json
```

Команда `run.py predict` без `--choice` читает `reports/selection.json` (`strict_fill`, fallback — `default_choice` из конфига). Команда `run.py resume` воспроизводит этапы из `selection.json` без перетирания выбранного победителя (для принудительного перевыбора по `dev3` предусмотрен флаг `--reselect`). Внутренний кэш бакетов (`cache_meta.json` и `run_meta.json`) проверяет хэш кода, конфигурации и сигнатуры входных Parquet-файлов и автоматически пересчитывает устаревшие бакеты при изменении кода или данных.

Отдельные команды после активации окружения:

- `python run.py prepare` — проверка SHA-256 архива, распаковка, нарезка истории и каталога по 48 бакетам
- `python run.py baseline` — персональная выдача `B4` с дополнением популярными объявлениями
- `python run.py validation` — оценка эвристик и источников на `-3` сутках (`dev3`)
- `python run.py candidates` — генерация обучающего набора на `-5` сутках (`train5`)
- `python run.py train [--reselect]` — обучение `CatBoostClassifier` и выбор модели по `dev3` (включая `strict_fill`)
- `python run.py preview` — независимый инференс только по `requests.parquet` (`31 038` запросов)
- `python run.py predict [--choice MODEL]` — инференс по `requests_extra.parquet` (`539 098` запросов) и извлечение `answer.csv`
- `python run.py check [--extra]` — независимая DuckDB-проверка `answer.csv`, `answer_extra.csv` и их согласованности
- `python run.py status` — состояние `STATUS.json` и количество посчитанных бакетов
- `python run.py resume [--reselect]` — возобновляемый прогон полного пайплайна по бакетам

Для тестов и воспроизведения исследовательской части:

```powershell
py -3.11 -m unittest discover -s tests
py -3.11 tests/smoke.py
```

Дополнительные диагностические и ablation-скрипты Stage 3 и 4 находятся в [research/](research/README.md).

## Метод (`strict_fill`, `algo_version = strict_fill_v2`)

Наблюдения до отсечки `T` группируются по `(microcat_id, region_id)`. Сначала удаляем опорное объявление и прошлые контакты (`first_t < T`). Вычисляем личный приоритет `intent`: `(1 + 0.45 * ln(1 + views) + 1.4 * [favs > 0]) / (1 + age_hours)^0.46`. Популярность сегмента учитывает просмотры, избранное и сообщения за двое суток и конверсию `(writers + 1)/(buyers + 40)`.

Поведенческий граф строится по сегменту за 14 суток (до 6 следующих событий пользователя в пределах 24 часов). Семя графа `select_graph_seeds` формируется строго одинаково для валидации и инференса: якорь + первые 4 допустимых объявления пользователя **после** фильтрации по активному каталогу и запрещённым объявлениям (`hist[:4]`, для `multi20` на `dev3` — `hist[:19]`).

В выбранном победителе **`strict_fill`** (`strict_fill_v2`) вся доступная личная история пользователя (`top`, упорядоченный по `-intent`) сохраняется строго наверху без вытеснения графовым и трендовым шумом, а недостающие до 500 кандидатов (в выдачу идут до 10) добираются через ранговое смешивание `fuse([(ms, 1.4), (co, 0.8), (nearby, 0.65), (trend, 0.45)])` по формуле `w / (10 + rank)`. Финальная выдача строится батч-инвариантно и подтверждена полным совпадением всех `31 038` строк между независимым `preview` и полным `predict`.

## Оценка и аудит

- Полный разбор валидации и разделение протоколов (`full-truth` vs `in_mix`, bootstrap `share(Δ > 0)`): [VALIDATION_REPORT.md](reports/VALIDATION_REPORT.md)
- Замеры влияния фикса `seeds` (`P1`) и парный bootstrap по покупателям: [seed_selection_comparison.json](reports/seed_selection_comparison.json)
- Сводная таблица экспериментов: [experiments.csv](reports/experiments.csv)
- Профилирование ресурсов: [PERFORMANCE_REPORT.md](reports/PERFORMANCE_REPORT.md)
- Внутренняя документация и handoff: [ARCHITECTURE.md](ARCHITECTURE.md), [MODEL_EXPLANATION.md](MODEL_EXPLANATION.md), [RESEARCH_MEMORY.md](RESEARCH_MEMORY.md), [HANDOFF.md](HANDOFF.md)
