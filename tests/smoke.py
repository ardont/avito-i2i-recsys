"""Run every stage in a temporary project, without using the real dataset."""

from pathlib import Path
import tempfile
import subprocess
import shutil
import sys
import json
import polars as pl

with tempfile.TemporaryDirectory() as td:
    work = Path(td)
    for name in ["src", "configs", "reports"]:
        shutil.copytree(name, work / name)
    for name in ["pipeline.py", "run.py", "check.py", "rank.py", "STATUS.json"]:
        shutil.copyfile(name, work / name)
    cfg = work / "configs/run.json"
    conf = json.loads(cfg.read_text())
    conf["buckets"] = 1
    cfg.write_text(json.dumps(conf))
    data = work / "bootcamp_w1_2027/data"
    data.mkdir(parents=True)
    records = []
    for d in [5, 3, 1]:
        t = -d * 86400
        for i in range(-4, 12):
            records.append((9, i, "view", (t - 600) * 10**6, 1, 1, 1))
        for u in [8, 16, 24, 32]:
            records.extend(
                [
                    (u, 1, "view", (t - 50) * 10**6, 1, 1, 1),
                    (u, 2, "view", (t - 49) * 10**6, 1, 1, 1),
                    (u, d, "first_text_message", (t + 60) * 10**6, 1, 1, 1),
                ]
            )
    h = pl.DataFrame(
        records,
        orient="row",
        schema=[
            "user_id",
            "item_id",
            "event_type",
            "event_time_offset_us",
            "microcat_id",
            "location_id",
            "region_id",
        ],
    )
    h = h.with_columns(
        pl.col("user_id", "item_id", "microcat_id", "location_id", "region_id").cast(
            pl.Int32
        )
    )
    h.write_parquet(data / "history.parquet")
    h.select(
        "item_id", "microcat_id", "location_id", "region_id"
    ).unique().write_parquet(data / "catalog.parquet")
    for s in ["", "_extra"]:
        pl.DataFrame(
            {
                "request_id": ["r_8_1"],
                "user_id": [8],
                "anchor_item_id": [1],
                "anchor_view_offset_us": [-1000000],
            }
        ).with_columns(
            pl.col("user_id", "anchor_item_id").cast(pl.Int32)
        ).write_parquet(data / f"requests{s}.parquet")
    for stage in [
        "status",
        "prepare",
        "baseline",
        "validation",
        "candidates",
        "train",
        "predict",
        "resume",
        "check",
    ]:
        args = [sys.executable, "run.py", stage]
        if stage == "check":
            args.append("--extra")
        subprocess.run(args, cwd=work, check=True)
        print(stage, "OK", flush=True)
