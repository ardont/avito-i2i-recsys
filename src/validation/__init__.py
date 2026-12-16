import json
import os
from pathlib import Path
import polars as pl
import duckdb

CONFIG = json.loads(
    Path(os.environ.get("AVITO_CONFIG", "configs/run.json")).read_text()
)
RAW = Path(CONFIG["data"])
CACHE = Path(CONFIG["cache"])
DAY = 86400
K = ["m", "r"]
C = pl.col


def partition(cfg):
    CACHE.mkdir(exist_ok=True, parents=True)
    db = duckdb.connect()
    Path(cfg["temp"]).mkdir(exist_ok=True, parents=True)
    for var, val in [
        ("memory_limit", cfg["memory_limit"]),
        ("threads", cfg["threads"]),
        ("temp_directory", cfg["temp"]),
        ("preserve_insertion_order", False),
    ]:
        db.execute(f"SET {var} = ?", [val])
    n = cfg["buckets"]
    for name in ["history", "catalog"]:
        dest = CACHE / name
        if (dest / "ok").exists():
            continue
        extra = (
            """user_id u, (event_time_offset_us//1000000)::INTEGER t,
        (case event_type when 'view' then 0 when 'favorite' then 1 else 2 end)::TINYINT e,"""
            if name == "history"
            else ""
        )
        sql = f"""SELECT {extra} item_id i,microcat_id m,region_id r,location_id l,
        hash(microcat_id,region_id)%{n} as bucket
        FROM '{RAW.as_posix()}/{name}.parquet' WHERE region_id IS NOT NULL"""
        db.execute(
            f"COPY ({sql}) TO '{dest.as_posix()}' (FORMAT parquet, PARTITION_BY (bucket), OVERWRITE)"
        )
        (dest / "ok").touch()
    if not (CACHE / "messages.parquet").exists():
        db.execute(f"""COPY (SELECT user_id u,item_id i,min(event_time_offset_us//1000000)::INTEGER first_t
        FROM '{RAW.as_posix()}/history.parquet' WHERE event_type='first_text_message'
        GROUP BY 1,2) TO '{CACHE.as_posix()}/messages.tmp' (FORMAT parquet)""")
        (CACHE / "messages.tmp").replace(CACHE / "messages.parquet")
    db.close()


def load_bucket(name, b):
    return pl.scan_parquet(
        str(CACHE / name / f"bucket={b}" / "*.parquet"), hive_partitioning=False
    ).collect(engine="streaming")


def queries(frame):
    return frame.select(
        pl.col("user_id").alias("u"),
        pl.col("anchor_item_id").alias("a"),
        (pl.col("anchor_view_offset_us") // 1000000).cast(pl.Int32).alias("at"),
        "request_id",
    )


def fold(h, t, mod):
    past = h.filter(C("t") < t)
    cat = past.sort("t").unique("i", keep="last").select("i", "l")
    # Sample by user before looking at targets. Keep the last view per anchor.
    q = (
        past.filter((C("t") >= t - 21600) & (C("e") == 0) & (C("u") % mod == 0))
        .group_by("u", "i")
        .agg(C("t").max().alias("at"))
        .rename({"i": "a"})
    )
    future = (
        h.filter((C("t") >= t) & (C("t") < t + DAY) & (C("e") == 2))
        .select("u", "i")
        .unique()
    )
    return past, cat, q, future
