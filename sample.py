"""Only pre-cutoff views enter the representativeness check."""

import duckdb
import json
from pathlib import Path

db = duckdb.connect()
db.execute("set threads=2")
db.execute("set memory_limit='850MB'")
db.execute("""create table q as select user_id u,item_id i,microcat_id m,region_id r,
    max(event_time_offset_us)//1000000+259200 t
    from 'bootcamp_w1_2027/data/history.parquet'
    where event_type='view' and region_id is not null
    and event_time_offset_us>=-280800000000 and event_time_offset_us< -259200000000
    group by all""")
result = {}
for key, where in [("all", "true"), ("sample", "u%8=0")]:
    result[key] = dict(
        zip(
            ["queries", "users", "anchors", "mean_time_s", "segments"],
            db.execute(
                f"select count(*),count(distinct u),count(distinct i),avg(t),count(distinct (m,r)) from q where {where}"
            ).fetchone(),
        )
    )
result["segment_tv"] = (
    db.execute("""with p as (select m,r,count(*) a,count(*) filter(u%8=0) s from q group by all)
    select sum(abs(a/(select sum(a) from p)-s/(select sum(s) from p)))/2 from p""").fetchone()[
        0
    ]
)
print(result)
Path("reports/sample.json").write_text(json.dumps(result, indent=2))
