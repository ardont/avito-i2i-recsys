"""Independent streaming verification against the original Parquet files."""

from pathlib import Path
import hashlib
import json
import csv
import sys
import duckdb
from src.validation import RAW

db = duckdb.connect()
db.execute("SET threads=2")
db.execute("SET memory_limit='850MB'")
db.execute("SET preserve_insertion_order=false")

raw = RAW.as_posix() + "/"
db.execute(f"create view cat as select * from '{raw}catalog.parquet'")
db.execute(
    f"create table msg as select distinct user_id,item_id from '{raw}history.parquet' where event_type='first_text_message'"
)
out = {}
for suffix in ["", "_extra"] if "--extra" in sys.argv else [""]:
    file = Path("submission/answer" + suffix + ".csv")
    assert suffix or file.stat().st_size <= 5000000
    with file.open(encoding="utf8") as f:
        rd = csv.reader(f)
        assert next(rd) == ["request_id", "item_ids"]
        n = short = 0
        for rid, value in rd:
            ids = list(map(int, value.split()))
            assert len(ids) == len(set(ids)) <= 10 and value == " ".join(map(str, ids))
            n += 1
            short += len(ids) < 10
    db.execute(f"""create or replace table q as select request_id,user_id,anchor_item_id,
      microcat_id m,region_id r,item_ids from '{raw}requests{suffix}.parquet' q
      join cat on item_id=anchor_item_id join read_csv('{file.as_posix()}',all_varchar=true) using(request_id)""")
    assert db.execute(
        "select count(*),count(distinct request_id) from q"
    ).fetchone() == (n, n)
    assert (
        db.execute(f"select count(*) from '{raw}requests{suffix}.parquet'").fetchone()[
            0
        ]
        == n
    )
    db.execute(
        """create or replace table rec as select *,unnest(string_split(item_ids,' '))::int i from q"""
    )
    assert not db.execute("""select count(*) from rec left join cat on item_id=i
      where item_id is null or i=anchor_item_id or m!=microcat_id or r!=region_id or r is null or region_id is null""").fetchone()[
        0
    ]
    assert not db.execute(
        "select count(*) from rec join msg on rec.user_id=msg.user_id and i=item_id"
    ).fetchone()[0]
    assert not db.execute("""with small as (select * from q where coalesce(len(string_split(item_ids,' ')),0)<10)
      select count(*) from small s join cat c on c.region_id=s.r and c.microcat_id=s.m
      anti join msg on msg.user_id=s.user_id and msg.item_id=c.item_id
      where c.item_id!=anchor_item_id and not list_contains(string_split(coalesce(item_ids,''),' '),c.item_id::varchar)""").fetchone()[
        0
    ]
    if suffix:
        assert not db.execute("""select count(*) from q join read_csv('submission/answer.csv',all_varchar=true) b
            using(request_id) where q.item_ids is distinct from b.item_ids""").fetchone()[
            0
        ]
    out[file.name] = dict(
        rows=n,
        short=short,
        size=file.stat().st_size,
        sha256=hashlib.sha256(file.read_bytes()).hexdigest(),
    )
print(out)
Path("reports/submission_validation.json").write_text(json.dumps(out, indent=2))
