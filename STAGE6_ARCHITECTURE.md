# Stage 6 Architecture (`STAGE6_ARCHITECTURE.md`)

```mermaid
flowchart LR
    HIST["history.parquet / buckets (t < T)"] --> TCG["Stage 6A: src/retrieval/temporal_contact.py (cutoffs C: C + 24h <= T)"]
    TCG --> SIGNALS["4 channels: anchor2msg, hist2msg, fav2msg, repeat2msg (count, buyers, p_cond, p_smooth, lift, dt)"]
    SIGNALS --> EVAL6A["Stage 6A Diagnostic (vs Strict Fill V2, B4, Multi20)"]
    SIGNALS --> FEAT6B["Stage 6B: Feature Table (user-item + TCG + item/segment + source ranks)"]
    FEAT6B --> SUP["Stage 6B: LogReg baseline -> CatBoostClassifier"]
    FEAT6B --> LTR["Stage 6C: CatBoostRanker (YetiRank / PairLogit)"]
    LTR --> CHECK["Isolated Temporal Tests + sub4/all48 + Bootstrap + Stage 6 Lockbox"]
```

## Разделение ресурсов и кэшей
- Worktree: `C:\Users\Maxim\Desktop\avito_stage6_worktree` (ветка `stage6-contact-prediction`).
- Сырые Parquet и готовые read-only бакеты из `artifacts/` читаются без модификации файлов Stage 5; промежуточные кэши и отчёты Stage 6 пишутся строго в `artifacts_stage6/` и `reports/stage6_*.json` внутри worktree.
- Конфигурация по умолчанию на `note17-2`: `configs/run_lowmem.json` (DuckDB <= 500MB, 2 потока, поочерёдно со Stage 5).
