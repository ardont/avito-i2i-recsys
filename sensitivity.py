"""Paired graph-window diagnostic on small segment sample from development only."""

from collections import Counter
import time
import threading
import pipeline as p
from src.validation import RAW, CACHE, pl, fold, DAY
import duckdb

threading.Thread(target=p.monitor, daemon=True).start()
t = -3 * DAY
cache = CACHE / "sensitivity"
cache.mkdir(parents=True, exist_ok=True)
db = duckdb.connect()
db.execute("set memory_limit='550MB'")
db.execute("set threads=2")
for name, sql in [
    (
        "pilot",
        f"""select user_id u,item_id i,microcat_id m,region_id r,location_id l,
      (event_time_offset_us//1000000)::integer t,
      (case event_type when 'view' then 0 when 'favorite' then 1 else 2 end)::tinyint e
      from '{RAW.as_posix()}/history.parquet'
      where region_id is not null and hash(microcat_id,region_id)%128=0""",
    ),
    (
        "blocked",
        f"""select user_id u,item_id i from '{RAW.as_posix()}/history.parquet'
      where user_id%8=0 and event_type='first_text_message' and event_time_offset_us < {t * 1000000}""",
    ),
]:
    f = cache / (name + ".parquet")
    if not f.exists():
        db.execute(f"copy ({sql}) to '{f.as_posix()}.tmp' (format parquet)")
        f.with_suffix(".parquet.tmp").replace(f)
db.close()
blocked = p.mapping(pl.read_parquet(cache / "blocked.parquet"))
groups = pl.read_parquet(cache / "pilot.parquet").partition_by(
    ["m", "r"], include_key=False
)
records = {}
for days in [14, 25]:
    start = time.monotonic()
    state = dict(rows=[], models={}, stats=Counter(), train=0, infer=0)
    for h in groups:
        past, cat, q, target = fold(h, t, 8)
        if q.height:
            p.segment(
                past,
                cat,
                q,
                p.mapping(target),
                blocked,
                t,
                "pilot",
                state,
                [],
                days=days,
            )
    s = state["stats"]
    record = dict(
        queries=s["requests"],
        positive=s["positive"],
        pairs=s["pairs"],
        seconds=time.monotonic() - start,
        peak=p.peak,
    )
    for name in ["co", "directed", "personal_multi", "mix"]:
        scores = state["models"][name]
        record[name] = dict(
            ndcg10=scores[0] / s["positive"],
            recall100=scores[7] / s["positive"],
            oracle=scores[1] / s["positive"],
        )
    records[days] = record
    print(days, record, flush=True)
    p.save(p.report / "sensitivity.json", records)
