"""Rebuild comparable reports from recorded fold results."""

import csv
import json
from pathlib import Path

p = Path("reports")


def read(name):
    return json.loads((p / (name + ".json")).read_text(encoding="utf8"))


rows = []
benchmark = {}
for part in ["train5", "dev3", "hold1"]:
    fold = read(part)
    s = fold["stats"]
    benchmark[part] = {
        k: s[k]
        for k in [
            "seconds",
            "train",
            "infer",
            "peak_mb",
            "requests",
            "positive",
            "pairs",
        ]
    }
    b = next(r for r in fold["results"] if r["model_id"] == "B4")
    for r in fold["results"]:
        r["role"] = part
        r["positive_pairs_found"] = s.get("hits_" + r["model_id"], 0)
        rows.append(r)
    if part == "train5":
        continue
    cb = read("cat_" + part[:-1])
    fit = read("fit")
    row = next(r for r in fold["results"] if r["model_id"] == "mix").copy()
    for k in [
        "ndcg10",
        "ndcg10_all",
        "hitrate10",
        "hitrate10_all",
        "recall10",
        "recall10_all",
        "recall20",
        "recall20_all",
        "recall50",
        "recall50_all",
    ]:
        row[k] = cb[k]
    row.update(
        model_id="catboost",
        gain=cb["ndcg10"] - b["ndcg10"],
        train_seconds=fit["seconds"],
        inference_seconds=cb["seconds"],
        peak_ram_mb=cb["peak_mb"],
        configuration=json.dumps(
            dict(
                iterations=200,
                depth=6,
                learning_rate=0.08,
                threads=4,
                seed=42,
                source="mix top100",
            )
        ),
    )
    for k in [200, 500]:
        row["recall" + str(k)] = row["recall" + str(k) + "_all"] = None
    rows.append(row)
for name in ["base_validation", "final_validation"]:
    if (p / (name + ".json")).exists():
        benchmark[name] = read(name)["resources"]
(p / "resource_benchmark.json").write_text(json.dumps(benchmark, indent=2))
for name, cols in [
    ("experiments", list(rows[0])),
    (
        "candidate_recall",
        [
            "role",
            "model_id",
            "recall10",
            "recall20",
            "recall50",
            "recall100",
            "recall200",
            "recall500",
            "oracle_ndcg10",
            "positive_pairs_found",
            "extra_pairs",
        ],
    ),
]:
    with (p / (name + ".csv")).open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
