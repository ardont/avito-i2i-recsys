"""Run from the project root after extracting public_dataset.zip."""

import os

os.environ.setdefault("POLARS_MAX_THREADS", "2")
from pathlib import Path
import json
import polars as pl
import pyarrow.parquet as pq

DATA = Path("bootcamp_w1_2027/data")
DAY = 86400_000_000
T = "event_time_offset_us"
KEY = ["microcat_id", "region_id"]
PAIR = ["user_id", "item_id"]


def batches(name):
    for batch in pq.ParquetFile(DATA / f"{name}.parquet").iter_batches(250_000):
        yield pl.from_arrow(batch)


def audit():
    q, extra = [
        pl.read_parquet(DATA / f"{n}.parquet") for n in ("requests", "requests_extra")
    ]
    results = {}
    for name, frame in (("requests", q), ("extra", extra)):
        a = frame["anchor_view_offset_us"]
        results[name] = dict(
            rows=len(frame),
            unique=frame["request_id"].n_unique(),
            users=frame["user_id"].n_unique(),
            anchors=frame["anchor_item_id"].n_unique(),
            nulls=sum(frame.null_count().row(0)),
            time=[a.min(), a.median(), a.max()],
        )
    results["missing_extra"] = q.join(extra, on=q.columns, how="anti").height
    del extra
    q = q.rename({"anchor_item_id": "item_id", "anchor_view_offset_us": T})
    users = q["user_id"].unique().implode()
    stats, personal = [], []
    nulls = 0
    for b in batches("history"):
        nulls += sum(b.null_count().row(0))
        stats.append(
            b.group_by("event_type").agg(
                pl.len(),
                pl.col(T).min().alias("start"),
                pl.col(T).max().alias("end"),
                (pl.col(T) >= -DAY).sum().alias("last_day"),
            )
        )
        personal.append(
            b.filter(pl.col("user_id").is_in(users)).select(*PAIR, T, "event_type")
        )
    results["history_nulls"] = nulls
    results["events"] = (
        pl.concat(stats)
        .group_by("event_type")
        .agg(
            pl.col("len", "last_day").sum(), pl.col("start").min(), pl.col("end").max()
        )
        .sort("event_type")
        .to_dicts()
    )
    h = pl.concat(personal)
    del personal
    results["user_events"] = len(h)
    results["unmatched_views"] = q.join(
        h.filter(pl.col("event_type") == "view"), on=PAIR + [T], how="anti"
    ).height
    print(results, flush=True)
    ids = q["item_id"].unique().implode()
    anchors = pl.concat(
        [b.filter(pl.col("item_id").is_in(ids)) for b in batches("catalog")]
    )
    results["missing_catalog"] = q.join(anchors, on="item_id", how="anti").height
    q = q.join(anchors, on="item_id", validate="m:1")
    groups = q.select(KEY).unique()
    parts = []
    cat_nulls = 0
    for b in batches("catalog"):
        cat_nulls += sum(b.null_count().row(0))
        parts.append(b.join(groups, on=KEY, how="semi").select("item_id", *KEY))
    cat = pl.concat(parts)
    del parts
    results.update(
        catalog_nulls=cat_nulls,
        groups=len(groups),
        catalog_in_groups=len(cat),
        duplicate_ids_in_groups=len(cat) - cat["item_id"].n_unique(),
    )
    seen = h.group_by(PAIR).agg(
        *[
            (pl.col("event_type") == e).any().cast(pl.Int32).alias(e)
            for e in ("view", "favorite", "first_text_message")
        ]
    )
    # Join only personal history to requests, never expand requests by the whole catalog.
    eligible = (
        seen.join(cat, on="item_id")
        .join(q.rename({"item_id": "anchor"}), on=["user_id", *KEY])
        .filter(pl.col("item_id") != pl.col("anchor"))
        .group_by("request_id")
        .agg(
            pl.col("first_text_message").sum(),
            pl.col("view", "favorite").filter(pl.col("first_text_message") == 0).sum(),
        )
    )
    counts = (
        q.join(cat.group_by(KEY).len(), on=KEY)
        .join(eligible, on="request_id", how="left")
        .fill_null(0)
        .with_columns(
            available=pl.col("len").cast(pl.Int64) - 1 - pl.col("first_text_message")
        )
    )
    for name in ("available", "view", "favorite", "first_text_message"):
        x = counts[name]
        results[name] = dict(
            positive=int((x > 0).sum()),
            below10=int((x < 10).sum()),
            quantiles=[x.quantile(p) for p in (0, 0.1, 0.5, 0.9, 1)],
        )
    Path("reports").mkdir(exist_ok=True)
    Path("reports/audit.json").write_text(json.dumps(results, indent=2))
    print(results, flush=True)


if __name__ == "__main__":
    audit()
