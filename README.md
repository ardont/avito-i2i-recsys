# Avito I2I Recommendation System

## Подготовленные воспроизводимые посылки

### Attempt 03 — Strict Fill V2 (Stepik Verified)
- **Модель**: `Strict Fill V2` (`algo_version = strict_fill_v2`, `choice = strict_fill`)
- **Попытка**: **#03** (подтверждена на Stepik)
- **Официальная метрика Stepik (`NDCG@10`)**: **`0.15187`**
- **Тег / ветка**: тег `submission-03`, ветка `main` (локальный коммит с `submission/`: `f55e2abcc5e39b95379690501fef525ffd6423d6`, доки `d8f2a1227b91faf2c9dc601d51b951c039da73e0`)
- **Размер / строки**: `4 153 579` байт, `31 038` запросов (`short = 1`)
- **SHA-256 `answer.csv`**: `7c39a8df2cac7f4eaa9978d62dc064764db235b27ce84cb11c6cba53e2d7f89d`
- **SHA-256 `answer_extra.csv`**: `b8d451778a15b804ed4addec3a0ada25a8ea063e4087043ef6f0516c1d485cb` (`72 135 587` байт, `539 098` строк)

### Attempt 04 — strict_fill_m4 (`M4_compete_weak1`)
- **Модель**: `strict_fill_m4` (вариант `M4_compete_weak1`, ветка `stage5-quality`, тег `submission-04`)
- **Локальная валидация (`sub4` vs `Strict Fill V2`)**: выигрыш на 6/6 dev-срезах (`-1d` +0.00056, `-2d` +0.00109, `-3d` +0.00043, `-4d` +0.00030, `-5d` +0.00001, `-6d` +0.00075), на слепом срезе `-7d` `0.24440` vs `0.24534` (`-0.00094`).
- **Размер / строки**: `4 153 204` байт, `31 038` запросов (`short = 1`, DuckDB `check.py` пройден)
- **SHA-256 `answer.csv`**: `0cf5c6dde966cac6f3f0d52c11468322dfff7fa54e205bc13c93622effc44d4b`

> Сгенерированные CSV-артефакты (`submission/answer.csv`, `submission/answer_extra.csv`, `submission/baseline.csv`, суммарно ~76 МБ) не включены в GitHub-репозиторий и детерминированно воспроизводятся локально из `bootcamp_w1_2027/public_dataset.zip`.

### Краткая архитектура
1. Строгая фильтрация событий до отсечки `T` внутри сегментов `(microcat_id, region_id)`, отбор активного каталога и исключение якорного объявления и прошлых контактов (`first_t < T`).
2. Ранжирование личной истории по формуле `intent` (`views`, `favs`, давность взаимодействия), 14-дневный поведенческий граф (`co`, `msg`, `vf`) с единым детерминированным набором семян `select_graph_seeds` (`anchor + hist[:4]`) и ранговое смешивание источников `fuse([(ms5, 1.4), (co, 0.8), (nearby, 0.65), (trend, 0.45)])`.
3. В `strict_fill` (`submission-03`) личная история фиксируется строго поверх графового заполнения; в `strict_fill_m4` (`submission-04`) слабые единичные просмотры (`favs=0`, `views=1`, давность `> 6h`) конкурируют с графом по формуле `fill_score + 1.8 * log1p(4 * intent)`.

### Воспроизведение с нуля (чистый клон)
Поместите исходный архив в `bootcamp_w1_2027/public_dataset.zip`, затем в PowerShell (Windows 11, Python 3.11):

```powershell
# Попытка 03 (Strict Fill V2):
git checkout submission-03
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe run.py prepare --config configs/run_lowmem.json
.\.venv\Scripts\python.exe -u run.py preview --config configs/run_lowmem.json --choice strict_fill
.\.venv\Scripts\python.exe run.py check --config configs/run_lowmem.json

# Попытка 04 (strict_fill_m4):
git checkout submission-04
.\.venv\Scripts\python.exe -u run.py preview --config configs/run_lowmem.json --choice strict_fill_m4
.\.venv\Scripts\python.exe run.py check --config configs/run_lowmem.json
```

### Экспериментальная ветка Stage 6
- Ветка **`stage6-contact-prediction`**: `Temporal Contact Graph` (18 строгих временных срезов `C + 24h <= T`), подтвердивший `+1.02 pp Recall@50` (`+154` новых таргетов) на `-3d`. Исходники `Stage 6B/6C` сохранены для дальнейших экспериментов; обучение прервано по жёсткому бюджету дедлайна.

# Avito I2I

Для каждого запроса выбираем до десяти активных объявлений той же микрокатегории и региона. Финальный проверенный файл для Stepik — `submission/answer.csv` (генерируется локально), полный расширенный ответ — `submission/answer_extra.csv` (генерируется локально), резервный базовый вариант — `submission/baseline.csv` (генерируется локально).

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
