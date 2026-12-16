import csv
from pathlib import Path
from itertools import islice
from src.validation import RAW, pl


def admissible(seq, banned, limit=500):
    return list(islice((i for i in seq if i not in banned), limit))


def validate_row(a, items, pool, blocked):
    assert len(items) == len(set(items)) == min(10, len(pool) - len(blocked)), (
        a,
        len(items),
        len(pool),
        len(blocked),
    )
    assert a not in items and not set(items) & blocked and set(items) <= pool


def publish(rows, extra):
    path = Path("submission")
    path.mkdir(exist_ok=True)
    by_id = dict(rows)
    assert len(by_id) == len(rows)
    stats = {}
    for suffix in ["_extra", ""] if extra else [""]:
        ids = pl.read_parquet(RAW / f"requests{suffix}.parquet")["request_id"].to_list()
        if suffix or not extra:
            assert set(ids) == by_id.keys()
        name = path / f"answer{suffix}.csv"
        tmp = name.with_suffix(".tmp")
        with tmp.open("w", encoding="utf8", newline="") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(["request_id", "item_ids"])
            for rid in ids:
                w.writerow([rid, by_id[rid]])
        with tmp.open(encoding="utf8") as f:
            rd = csv.reader(f)
            assert next(rd) == ["request_id", "item_ids"]
            for rid, row in zip(ids, rd, strict=True):
                assert row == [rid, by_id[rid]]
        if not suffix:
            assert tmp.stat().st_size <= 5_000_000
        tmp.replace(name)
        stats[name.name] = dict(
            rows=len(ids),
            short=sum(len(by_id[i].split()) < 10 for i in ids),
            bytes=name.stat().st_size,
        )
    return stats
