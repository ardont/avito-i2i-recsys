"""Extract low-memory validation subsets (sub16 and sub4) from DuckDB without exceeding 350 MB RAM.

Creates:
- artifacts/sub16/hist.parquet, messages.parquet
- artifacts/sub4/hist/b=<bucket>/..., messages.parquet

Usage:
    py -3.11 research/extract_subsets.py --subset sub4
    py -3.11 research/extract_subsets.py --subset sub16
"""
import argparse
import pathlib
import duckdb

REPO = pathlib.Path(__file__).resolve().parent.parent
DATA = REPO / "data"
ARTIFACTS = REPO / "artifacts"


def extract_sub16() -> None:
    out = ARTIFACTS / "sub16"
    out.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    con.execute("SET memory_limit='350MB'; SET threads=2;")
    con.execute(
        f"""
        COPY (
            SELECT * FROM read_parquet('{DATA.as_posix()}/hist.parquet')
            WHERE abs(hash(m, r)) % 48 % 16 = 0
        ) TO '{out.as_posix()}/hist.parquet' (FORMAT PARQUET);
        """
    )
    con.execute(
        f"""
        COPY (
            SELECT * FROM read_parquet('{DATA.as_posix()}/messages.parquet')
            WHERE abs(hash(m, r)) % 48 % 16 = 0
        ) TO '{out.as_posix()}/messages.parquet' (FORMAT PARQUET);
        """
    )
    print("Saved sub16 subset to", out)


def extract_sub4() -> None:
    out = ARTIFACTS / "sub4"
    hist_dir = out / "hist"
    hist_dir.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    con.execute("SET memory_limit='350MB'; SET threads=2;")
    # Bucket partitions follow partition() hash(m, r) % 48; sub4 keeps b % 4 == 0 (12 of 48 buckets).
    buckets_src = ARTIFACTS / "buckets"
    if buckets_src.exists():
        con.execute(
            f"""
            COPY (
                SELECT * FROM read_parquet('{buckets_src.as_posix()}/b=*/*.parquet', hive_partitioning=1)
                WHERE b % 4 = 0
            ) TO '{hist_dir.as_posix()}' (FORMAT PARQUET, PARTITION_BY (b), OVERWRITE_OR_IGNORE 1);
            """
        )
    else:
        con.execute(
            f"""
            COPY (
                SELECT *, (abs(hash(m, r)) % 48) AS b
                FROM read_parquet('{DATA.as_posix()}/hist.parquet')
                WHERE (abs(hash(m, r)) % 48) % 4 = 0
            ) TO '{hist_dir.as_posix()}' (FORMAT PARQUET, PARTITION_BY (b), OVERWRITE_OR_IGNORE 1);
            """
        )
    con.execute(
        f"""
        COPY (
            SELECT * FROM read_parquet('{DATA.as_posix()}/messages.parquet')
            WHERE u IN (SELECT DISTINCT u FROM read_parquet('{hist_dir.as_posix()}/b=*/*.parquet'))
        ) TO '{out.as_posix()}/messages.parquet' (FORMAT PARQUET);
        """
    )
    print("Saved sub4 subset to", out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--subset", choices=["sub16", "sub4", "all"], default="sub4")
    args = parser.parse_args()
    if args.subset in ("sub16", "all"):
        extract_sub16()
    if args.subset in ("sub4", "all"):
        extract_sub4()
