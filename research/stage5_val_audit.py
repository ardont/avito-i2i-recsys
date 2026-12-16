"""Stage 5 Phase 1: Validation Audit & sub4 Representativeness.
1. Inspects requests.parquet (T=0) across all 48 buckets vs sub4 (12 buckets):
   anchor_view_offset_us distribution, segment pool size, buyer history length, has_fav share.
2. Compares sub4 vs full 48/48 buckets on dev3 (-3d) and analyzes why NDCG@10 varies across opened folds (-1, -2, -3, -5) and extra dev folds (-4, -6), positive-only vs all-requests, novel-target rate.
3. Checks ONLY target-blind query/past volume on -7d (sealed Stage 5 Blind Lockbox — targets NOT evaluated!).
"""
import gc
import json
import os
import pathlib
import sys
import time
from collections import defaultdict
from itertools import chain
import numpy as np
import polars as pl

os.environ.setdefault("AVITO_CONFIG", str(pathlib.Path(__file__).resolve().parent.parent / "configs" / "run_lowmem.json"))
sys.stdout.reconfigure(encoding="utf-8")
REPO = pathlib.Path(__file__).resolve().parent.parent
os.chdir(REPO)
sys.path.insert(0, str(REPO))

from src.validation import CACHE, DAY, K, RAW, C, fold, load_bucket, partition, queries
from src.retrieval import graph, popularity, personal, multi, fuse, intent
from src.inference import admissible
from src.metrics import score

cfg = json.loads((REPO / "configs/run_lowmem.json").read_text(encoding="utf-8"))
partition(cfg)

sub4 = REPO / "artifacts" / "sub4"
msg_all_full = pl.read_parquet(CACHE / "messages.parquet")
msg_all_sub4 = pl.read_parquet(sub4 / "messages.parquet")


def inspect_requests_t0():
    req = queries(pl.read_parquet(RAW / "requests.parquet"))
    at_vals = req["at"].to_numpy()
    print(
        f"T=0 requests.parquet: n={len(at_vals)} anchor_t min={at_vals.min()} p50={int(np.median(at_vals))} max={at_vals.max()} "
        f"in_last_6h={(at_vals >= -21600).mean():.4f} in_last_24h={(at_vals >= -86400).mean():.4f}",
        flush=True,
    )
    stats = {"all48": [], "sub4": []}
    for b in range(48):
        cat = load_bucket("catalog", b)
        keys = req.join(cat.select(C("i").alias("a"), *K), on="a")
        if keys.is_empty():
            continue
        h = load_bucket("history", b).join(keys.select(K).unique(), on=K, how="semi")
        banned_map = {
            u: set(items)
            for u, items in msg_all_full.filter(C("first_t") < 0)
            .join(keys.select("u").unique(), on="u", how="semi")
            .group_by("u").agg(C("i")).iter_rows()
        }
        hs = h.partition_by(K, as_dict=True, include_key=False)
        cats = cat.partition_by(K, as_dict=True, include_key=False)
        for key, qseg in keys.partition_by(K, as_dict=True, include_key=False).items():
            cseg = cats.pop(key)
            pool = set(cseg["i"])
            hseg = hs.get(key)
            p = personal(hseg, qseg["u"].unique(), 0) if hseg is not None else defaultdict(list)
            psz = len(pool)
            for row in qseg.iter_rows(named=True):
                u, a = row["u"], row["a"]
                banned = (banned_map.get(u, set()) & pool) | {a}
                hist = [x for x in p[u] if x["i"] in pool and x["i"] not in banned]
                hlen = len(hist)
                has_fav = int(any(x["favs"] > 0 for x in hist))
                rec = (psz, hlen, has_fav, len(p[u]))
                stats["all48"].append(rec)
                if b % 4 == 0:
                    stats["sub4"].append(rec)
        del cat, h, hs, cats
        gc.collect()

    out = {}
    for lbl, recs in stats.items():
        arr = np.array(recs)
        psz, hlen, fav, raw_len = arr[:, 0], arr[:, 1], arr[:, 2], arr[:, 3]
        out[lbl] = {
            "n_requests": int(len(arr)),
            "pool_median": int(np.median(psz)),
            "pool_lt_1k": round(float((psz < 1000).mean()), 4),
            "pool_lt_10k": round(float((psz < 10000).mean()), 4),
            "hist_zero_share": round(float((hlen == 0).mean()), 4),
            "hist_1_9_share": round(float(((hlen >= 1) & (hlen <= 9)).mean()), 4),
            "hist_ge10_share": round(float((hlen >= 10).mean()), 4),
            "hist_mean": round(float(hlen.mean()), 3),
            "has_fav_share": round(float(fav.mean()), 4),
        }
    return out


def eval_fold_diagnostics(days: int, use_full48: bool = False, blind_only: bool = False):
    t = -days * DAY
    t0 = time.monotonic()
    msg_src = msg_all_full if use_full48 else msg_all_sub4
    blocked_map = {
        u: set(items)
        for u, items in msg_src.filter(C("first_t") < t).group_by("u").agg(C("i")).iter_rows()
    }
    buckets = range(48) if use_full48 else range(0, 48, 4)

    totals = defaultdict(float)
    q_feats = []  # (pool_sz, hlen, has_fav, is_pos, novel_targets, sf_ndcg)
    for b in buckets:
        if use_full48:
            hb = load_bucket("history", b)
        else:
            bdir = sub4 / "hist" / f"b={b}"
            hb = pl.scan_parquet(str(bdir / "*.parquet"), hive_partitioning=False).collect(engine="streaming")
        for h in hb.partition_by(["m", "r"], include_key=False):
            past, cat, q, fut = fold(h, t, 8)
            if q.is_empty():
                continue
            pool = set(cat["i"])
            users = q["u"].unique()
            p = personal(past, users, t)
            psz = len(pool)

            if blind_only:
                for row in q.iter_rows(named=True):
                    u, a = row["u"], row["a"]
                    banned = (blocked_map.get(u, set()) & pool) | {a}
                    hist = [x for x in p[u] if x["i"] in pool and x["i"] not in banned]
                    totals["requests"] += 1
                    q_feats.append((psz, len(hist), int(any(x["favs"] > 0 for x in hist)), 0, 0, 0.0))
                continue

            tmap = {u: set(items) for u, items in fut.group_by("u").agg(C("i")).iter_rows()} if not fut.is_empty() else {}
            ranks = popularity(past, cat, t)
            pop = ranks["i"].to_list()
            loc = dict(cat.iter_rows())
            local = defaultdict(list)
            for i in pop:
                if len(local[loc[i]]) < 100:
                    local[loc[i]].append(i)

            seeds = set(q["a"])
            for row in q.iter_rows(named=True):
                u, a = row["u"], row["a"]
                banned = (blocked_map.get(u, set()) & pool) | {a}
                hist_items = [x["i"] for x in p[u] if x["i"] in pool and x["i"] not in banned]
                seeds.update(hist_items[:4])
            graphs = graph(past, seeds, t, ranks, days=14)

            for row in q.iter_rows(named=True):
                u, a = row["u"], row["a"]
                banned = (blocked_map.get(u, set()) & pool) | {a}
                history = [x for x in p[u] if x["i"] in pool and x["i"] not in banned]
                recent_items = [x["i"] for x in history]
                top = [x["i"] for x in sorted(history, key=lambda x: -intent(x, t))]
                top_set = set(top)
                trend = admissible(pop, banned, 500)
                nearby = admissible(local[loc[a]], banned, 100)
                base = list(dict.fromkeys(chain(top, trend)))[:500]
                co, _, _ = [admissible(g.get(a, []), banned) for g in graphs]
                ms = admissible(multi([a] + recent_items[:4], graphs), banned)
                sf = list(dict.fromkeys(chain(top, fuse([(ms, 1.4), (co, 0.8), (nearby, 0.65), (trend, 0.45)]))))[:500]

                truth = (tmap.get(u, set()) & pool) - banned
                hlen = len(history)
                has_fav = int(any(x["favs"] > 0 for x in history))
                totals["requests"] += 1
                if truth:
                    totals["pos"] += 1
                    totals["pairs"] += len(truth)
                    novel_cnt = len(truth - top_set)
                    totals["novel_pairs"] += novel_cnt
                    totals["pos_hist0"] += int(hlen == 0)
                    totals["pos_has_fav"] += has_fav
                    s_sf = score(sf, truth)
                    s_b4 = score(base, truth)
                    totals["sf_ndcg10"] += s_sf[0]
                    totals["sf_oracle10"] += s_sf[1]
                    totals["sf_hr10"] += s_sf[2]
                    totals["sf_r100"] += s_sf[7]
                    totals["b4_ndcg10"] += s_b4[0]
                    totals["b4_r100"] += s_b4[7]
                    if hlen == 0:
                        totals["sf_ndcg10_h0"] += s_sf[0]
                    elif has_fav:
                        totals["sf_ndcg10_fav"] += s_sf[0]
                    else:
                        totals["sf_ndcg10_view"] += s_sf[0]
                        totals["pos_view_only"] += 1
                    q_feats.append((psz, hlen, has_fav, 1, novel_cnt, s_sf[0]))
                else:
                    q_feats.append((psz, hlen, has_fav, 0, 0, 0.0))
        del hb
        gc.collect()

    arr = np.array(q_feats)
    psz, hlen, fav = arr[:, 0], arr[:, 1], arr[:, 2]
    n_req = int(totals["requests"])
    res = {
        "days": days,
        "scope": "all48" if use_full48 else "sub4",
        "blind_only": blind_only,
        "seconds": round(time.monotonic() - t0, 1),
        "requests": n_req,
        "pool_median": int(np.median(psz)),
        "pool_lt_10k": round(float((psz < 10000).mean()), 4),
        "hist_zero_share": round(float((hlen == 0).mean()), 4),
        "hist_ge10_share": round(float((hlen >= 10).mean()), 4),
        "hist_mean": round(float(hlen.mean()), 3),
        "has_fav_share": round(float(fav.mean()), 4),
    }
    if not blind_only:
        n_pos = max(1, int(totals["pos"]))
        n_pairs = max(1, int(totals["pairs"]))
        res.update({
            "pos": int(totals["pos"]),
            "pos_rate": round(totals["pos"] / max(1, n_req), 5),
            "pairs": int(totals["pairs"]),
            "pairs_per_pos": round(totals["pairs"] / n_pos, 3),
            "novel_target_share": round(totals["novel_pairs"] / n_pairs, 4),
            "pos_hist0_share": round(totals["pos_hist0"] / n_pos, 4),
            "pos_has_fav_share": round(totals["pos_has_fav"] / n_pos, 4),
            "strict_fill_ndcg10_pos": round(totals["sf_ndcg10"] / n_pos, 5),
            "strict_fill_ndcg10_all": round(totals["sf_ndcg10"] / max(1, n_req), 5),
            "strict_fill_oracle10": round(totals["sf_oracle10"] / n_pos, 5),
            "strict_fill_hr10": round(totals["sf_hr10"] / n_pos, 5),
            "strict_fill_r100": round(totals["sf_r100"] / n_pos, 5),
            "b4_ndcg10_pos": round(totals["b4_ndcg10"] / n_pos, 5),
            "b4_ndcg10_all": round(totals["b4_ndcg10"] / max(1, n_req), 5),
            "b4_r100": round(totals["b4_r100"] / n_pos, 5),
            "sf_ndcg_if_h0": round(totals["sf_ndcg10_h0"] / max(1, int(totals["pos_hist0"])), 5),
            "sf_ndcg_if_view_only": round(totals["sf_ndcg10_view"] / max(1, int(totals["pos_view_only"])), 5),
            "sf_ndcg_if_has_fav": round(totals["sf_ndcg10_fav"] / max(1, int(totals["pos_has_fav"])), 5),
        })
    return res


def main():
    out = {}
    out["requests_t0"] = inspect_requests_t0()
    print("T0 STATS:", json.dumps(out["requests_t0"]), flush=True)
    out["folds"] = []
    # Full 48/48 on dev3 (-3d) to compare sub4 vs all48 directly, plus sub4 across -1..-6 and target-blind -7
    for days, full48, blind in [
        (3, True, False),
        (3, False, False),
        (1, False, False),
        (2, False, False),
        (4, False, False),
        (5, False, False),
        (6, False, False),
        (7, False, True),  # Sealed Stage 5 Blind Lockbox: query/past features ONLY!
    ]:
        r = eval_fold_diagnostics(days, use_full48=full48, blind_only=blind)
        out["folds"].append(r)
        print("FOLD:", json.dumps(r), flush=True)
    dest = REPO / "reports" / "stage5_val_audit.json"
    dest.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("Saved", dest, flush=True)


if __name__ == "__main__":
    main()
