# Graph Report - тестовое рекомендашки авито  (2026-12-16)

## Corpus Check
- 47 files · ~14,352 words
- Verdict: corpus is large enough that graph structure adds value.

## Summary
- 94 nodes · 134 edges · 16 communities (6 shown, 9 thin omitted)
- Extraction: 99% EXTRACTED · 1% INFERRED · 0% AMBIGUOUS · INFERRED: 2 edges (avg confidence: 0.85)
- Token cost: 0 input · 0 output

## Graph Freshness
- Built from commit: `4d5bff18`
- Run `git rev-parse HEAD` and compare to check if the graph is stale.
- Run `graphify update .` after code changes (no API cost).

## Community Hubs (Navigation)
- contacts.py
- pipeline.py
- README.md
- segment
- score
- Исследовательская память
- run.py
- summarize.py
- AGENTS.md
- ARCHITECTURE.md
- check.py
- HANDOFF.md
- windows.md
- sample.py
- smoke.py

## God Nodes (most connected - your core abstractions)
1. `segment()` - 13 edges
2. `score()` - 9 edges
3. `bucket()` - 7 edges
4. `main()` - 7 edges
5. `run()` - 6 edges
6. `save()` - 5 edges
7. `evaluate()` - 5 edges
8. `load_bucket()` - 5 edges
9. `fold()` - 5 edges
10. `Avito I2I` - 5 edges

## Surprising Connections (you probably didn't know these)
- `segment()` --calls--> `admissible()`  [EXTRACTED]
  pipeline.py → src/inference/__init__.py
- `segment()` --calls--> `validate_row()`  [EXTRACTED]
  pipeline.py → src/inference/__init__.py
- `segment()` --calls--> `score()`  [EXTRACTED]
  pipeline.py → src/metrics/__init__.py
- `bucket()` --calls--> `load_bucket()`  [EXTRACTED]
  pipeline.py → src/validation/__init__.py
- `rerank()` --calls--> `evaluate()`  [EXTRACTED]
  pipeline.py → rank.py

## Import Cycles
- None detected.

## Communities (16 total, 9 thin omitted)

### Community 0 - "contacts.py"
Cohesion: 0.43
Nodes (5): Measure prior signals for last-day contacts, independent of the test cohort., research(), audit(), batches(), Run from the project root after extracting public_dataset.zip.

### Community 1 - "pipeline.py"
Cohesion: 0.22
Nodes (15): bucket(), complete(), main(), mapping(), monitor(), rerank(), run(), save() (+7 more)

### Community 2 - "README.md"
Cohesion: 0.12
Nodes (12): Avito I2I, В продакшене, Как воспроизвести, Метод, Оценка, Что предшествует сообщению, Avito I2I · первичный анализ, Данные и контроль качества (+4 more)

### Community 3 - "segment"
Cohesion: 0.24
Nodes (9): segment(), fuse(), graph(), intent(), multi(), personal(), popularity(), Segment-level retrieval. No dense request x catalog arrays. (+1 more)

### Community 4 - "score"
Cohesion: 0.23
Nodes (7): evaluate(), fit(), load(), Cross-time classifier. Keep identifiers out of the model., score(), load_bucket(), Metrics

### Community 5 - "Исследовательская память"
Cohesion: 0.50
Nodes (3): Исследовательская память, Точная спецификация версии 033d311, Что измерено

## Knowledge Gaps
- **16 isolated node(s):** `Avito I2I`, `Пайплайн`, `Передача проекта`, `Как воспроизвести`, `Метод` (+11 more)
  These have ≤1 connection - possible missing edges or undocumented components. (Counts symbols only; 39 node(s) total have ≤1 connection when file, concept and rationale nodes are included.)
- **9 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `score()` connect `score` to `pipeline.py`, `segment`?**
  _High betweenness centrality (0.066) - this node is a cross-community bridge._
- **Why does `segment()` connect `segment` to `pipeline.py`, `score`?**
  _High betweenness centrality (0.032) - this node is a cross-community bridge._
- **Why does `load_bucket()` connect `score` to `pipeline.py`?**
  _High betweenness centrality (0.014) - this node is a cross-community bridge._
- **What connects `Avito I2I`, `Пайплайн`, `Передача проекта` to the rest of the system?**
  _16 weakly-connected nodes found - possible documentation gaps or missing edges._
- **Should `README.md` be split into smaller, more focused modules?**
  _Cohesion score 0.11764705882352941 - nodes in this community are weakly interconnected._