# Research Scripts (`research/`)

Скрипты исследовательской ветки Stage 3, на основе которых были диагностированы ошибки ранжирования `personal_multi`, отвергнут `PairLogitPairwise` (переобучение на `-5d` с падением на `-2d`), проверены гипотезы `A–E` и выбран `strict_fill`.

## Состав каталога
- `extract_subsets.py` — низкопамятевое извлечение стратифицированных подвыборок `artifacts/sub16` (`1/16`) и `artifacts/sub4` (`12` из `48` бакетов, `b % 4 == 0`) через DuckDB (`memory_limit='350MB'`).
- `run_abc.py` — первичная диагностика на `sub16`: почему `personal_multi` проигрывает `B4` у пользователей с избранным (`has_fav`), и проверка 3-этапного скоринга / `strict_fill`.
- `run_exp_d.py` — обучение `CatBoostClassifier` vs `CatBoostRanker` (`YetiRank`, `PairLogitPairwise`) и ансамблей на `sub16` (`train5 -> dev3`).
- `sub4_exp.py` — полный пересчёт кандидатов и богатых признаков (`RICH_25`) на `sub4` (`12` бакетов) для `train5 (-5d)` и `dev3 (-3d)`, сохранение полных `ground_truth` меток.
- `sub4_exp_d.py` — обучение и оценка `CatBoostRanker` (`YetiRank`, `PairLogitPairwise`), эвристик и гипотез `A–E` (пороги `tau`, `lock_K`, веса хвоста) на `sub4 dev3`.
- `sub4_val2.py` — независимая проверка замороженных параметров на нетронутом срезе `val2 (-2d)` (`854` pos, `2 225` пар) и контрольный прогон на `hold1 (-1d)` при **полных знаменателях истинных целей**.
- `check_ae_boot.py` — 2 000-кратный парный user-level bootstrap на `sub4 dev3 (-3d)` при полных знаменателях истинных целей.
- `check_boot_d2_d5.py` — 2 000-кратный парный user-level bootstrap на `sub4 train5 (-5d)` и `val2 (-2d)` в **in-mix протоколе** (метки ограничены пулом `mix[:100]`, где знаменатели `IDEAL` уменьшаются — подробно описано в `reports/VALIDATION_REPORT.md`).
- `sub4_full_truth_boot.py` — Stage 4 проверка парного user-level bootstrap (`val2 -2d` и `hold1 -1d`) при **полных знаменателях** + измерение влияния бага `seeds` (`P1`).

## Важно про воспроизведение
1. Все скрипты рассчитаны на запуск на локальной машине с `configs/run_lowmem.json` (DuckDB <= 500 MB) после подготовки `artifacts/sub4` через `research/extract_subsets.py`.
2. Статистическая величина `share(Δ > 0)` означает **эмпирическую долю бутстреп-выборок по `user_id` с положительной разницей**, а не классический frequentist p-value.
