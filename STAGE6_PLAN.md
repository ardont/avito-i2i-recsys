# Stage 6 — Avito Contact Prediction V3 (`STAGE6_PLAN.md`)

## Главная цель
Построение направленного **Temporal Contact Graph** на целевое событие `first_text_message` в будущих 24-часовых окнах (`C <= t < C + 24h`) и прямое supervised-прогнозирование контакта (`LogisticRegression` -> `CatBoostClassifier` -> `CatBoostRanker`), без жёсткого `chain(personal_top, fill_pool)`.

## Жёсткая изоляция и временные инварианты
- Ветка: `stage6-contact-prediction` в изолированном worktree `C:\Users\Maxim\Desktop\avito_stage6_worktree`.
- Базовая замороженная версия `main` (`f55e2ab`/`d8f2a12`), `AVITO_FINAL`, `AVITO_ATTEMPTS/01..03` и артефакты/процессы Stage 5 **не затрагиваются**.
- **Правило отсутствия временных утечек:** для любой оценочной или обучающей отсечки `T` все обучающие отсечки графа, статистик и таргетов обязаны полностью завершиться до `T`: `C + 24h <= T` (при `C = T - k*24h`, `k >= 1`).
- **Срезы:** `-7d` зарезервирован для Stage 5. В качестве **независимого lockbox Stage 6 (`stage6_blind`)** предварительно резервируется неиспользованное ранее окно **`-8d`** (`[-8d, -7d)` — будет проверено по истории экспериментов до открытия целей), а обучение и отладка ведутся на более ранних окнах (`C <= -9d` при проверке на `-8d`, либо `-10..-4d` при разработке на `-3d`) со строгим соблюдением `C + 24h <= T`.

## Последовательность этапов
1. **Stage 6A — Temporal Contact Graph (`src/retrieval/temporal_contact.py`):**
   - Отдельные типы связей до отсечки `C`: `anchor_view -> future_msg`, `hist_view -> future_msg`, `fav -> future_msg`, `repeated_view -> future_msg`.
   - Признаки пары: `pairs_cnt`, `unique_buyers`, `src_obs`, `cond_prob`, `smoothed_prob` (`(k + α·p0) / (n + α)`), `lift` к популярности сегмента, экспоненциальная свежесть и распределение `Δt = t_msg - t_src` (дедупликация на уровне `(user, anchor, item)`).
   - Окна истории `7 / 14 / 21` суток и контроль дополнительного `Recall` к `V2` / `Multi20` / графу Stage 5.
2. **Stage 6B — Supervised Contact Prediction:** парный датасет `(request, candidate)` из реальных источников кандидатов + честные hard negatives (LogReg baseline -> CatBoostClassifier).
3. **Stage 6C — Learning to Rank:** `CatBoostRanker` (`YetiRank` / `PairLogit`) с группировкой по `request_id`, честная конкуренция новых и личных объявлений в Top-10.
4. **Stage 6D (при ресурсах/приросте):** 2-step / damped PPR / contact-aware Session KNN.
5. **Оценка:** `sub4` -> перепроверка на `all48`, user paired bootstrap, positive-only & all-requests, сегменты `hist=0 / 1-3 / 4-9 / >=10 / view_only / has_fav`.
