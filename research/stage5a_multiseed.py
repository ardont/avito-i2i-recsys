"""Stage 5A-1: Multi-seed variants inside Strict Fill (sub4 folds -3d, -4d, -6d).
Tests multi5 (V2 baseline), multi10, multi15, multi20, decay tuning, and adaptive seed count,
recording full Stage 5 metrics + segments (hist=0, view_only, has_fav, small/large pool) + user bootstrap.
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
import psutil

os.environ.setdefault("AVITO_CONFIG", str(pathlib.Path(__file__).resolve().parent.parent / "configs" / "run_lowmem.json"))
sys.stdout.reconfigure(encoding="utf-8")
REPO = pathlib.Path(__file__).resolve().parent.parent
os.chdir(REPO)
sys.path.insert(0, str(REPO))

from src.validation import DAY, C, fold
from src.retrieval import graph, popularity, personal, fuse, intent
from src.inference import admissible
from src.metrics import score

sub4 = REPO / "artifacts" / "sub4"
msg_all = pl.read_parquet(sub4 / "messages.parquet")
bucket_dirs = sorted((sub4 / "hist").glob("b=*"))
proc = psutil.Process()


def multi_custom(seeds, graphs, per_seed_k=40, decay=0.35, limit=150, chan_w=(1.0, 1.8, 0.7)):
    return fuse(
        [
            (g.get(i, [])[:per_seed_k], w / (1 + j * decay))
            for j, i in enumerate(seeds)
            for g, w in zip(graphs, chan_w)
        ],
        limit,
    )


def user_bootstrap(per_user, a_key, b_key, n_boot=2000, seed=42):
    rng = np.random.default_rng(seed)
    users = sorted(per_user.keys())
    sum_a = np.array([sum(per_user[u][a_key]) for u in users])
    sum_b = np.array([sum(per_user[u][b_key]) for u in users])
    cnt = np.array([len(per_user[u][a_key]) for u in users])
    m = len(users)
    idx = rng.integers(0, m, size=(n_boot, m))
    diff = (sum_a[idx].sum(axis=1) / cnt[idx].sum(axis=1)) - (sum_b[idx].sum(axis=1) / cnt[idx].sum(axis=1))
    return {
        "delta": round(float(sum_a.sum() / cnt.sum() - sum_b.sum() / cnt.sum()), 5),
        "ci95": [round(float(np.percentile(diff, 2.5)), 5), round(float(np.percentile(diff, 97.5)), 5)],
        "share_gt_0": round(float((diff > 0).mean()), 4),
    }


VARIANTS = [
    "V2_multi5",
    "sf_multi10",
    "sf_multi15",
    "sf_multi20",
    "sf_m10_d025_k60_l250",
    "sf_m20_d020_k60_l300",
    "sf_adaptive_5_20",
]


def eval_fold(days: int):
    t = -days * DAY
    t0 = time.monotonic()
    peak_mb = proc.memory_info().rss // (1024 * 1024)
    blocked_map = {
        u: set(items)
        for u, items in msg_all.filter(C("first_t") < t).group_by("u").agg(C("i")).iter_rows()
    }

    totals = {v: defaultdict(float) for v in VARIANTS}
    per_user = defaultdict(lambda: defaultdict(list))
    changed_all = defaultdict(int)
    n_reqs = n_pos = 0

    for bdir in bucket_dirs:
        hb = pl.scan_parquet(str(bdir / "*.parquet"), hive_partitioning=False).collect(engine="streaming")
        for h in hb.partition_by(["m", "r"], include_key=False):
            past, cat, q, fut = fold(h, t, 8)
            if q.is_empty():
                continue
            tmap = {u: set(items) for u, items in fut.group_by("u").agg(C("i")).iter_rows()} if not fut.is_empty() else {}
            pool = set(cat["i"])
            users = q["u"].unique()
            p = personal(past, users, t)
            ranks = popularity(past, cat, t)
            pop = ranks["i"].to_list()
            loc = dict(cat.iter_rows())
            local = defaultdict(list)
            for i in pop:
                if len(local[loc[i]]) < 100:
                    local[loc[i]].append(i)

            # Build graph once covering up to 19 history items (validates multi20 cleanly; invariant for k<=20)
            seeds = set(q["a"])
            for row in q.iter_rows(named=True):
                u, a = row["u"], row["a"]
                banned = (blocked_map.get(u, set()) & pool) | {a}
                hist_items = [x["i"] for x in p[u] if x["i"] in pool and x["i"] not in banned]
                seeds.update(hist_items[:19])
            graphs = graph(past, seeds, t, ranks, k=100, days=14)
            peak_mb = max(peak_mb, proc.memory_info().rss // (1024 * 1024))

            for row in q.iter_rows(named=True):
                u, a = row["u"], row["a"]
                n_reqs += 1
                banned = (blocked_map.get(u, set()) & pool) | {a}
                history = [x for x in p[u] if x["i"] in pool and x["i"] not in banned]
                recent = [x["i"] for x in history]
                top = [x["i"] for x in sorted(history, key=lambda x: -intent(x, t))]
                trend = admissible(pop, banned, 500)
                nearby = admissible(local[loc[a]], banned, 100)
                co = admissible(graphs[0].get(a, []), banned)

                ms5 = admissible(multi_custom([a] + recent[:4], graphs), banned)
                ms10 = admissible(multi_custom([a] + recent[:9], graphs), banned)
                ms15 = admissible(multi_custom([a] + recent[:14], graphs), banned)
                ms20 = admissible(multi_custom([a] + recent[:19], graphs), banned)
                ms10_wide = admissible(multi_custom([a] + recent[:9], graphs, per_seed_k=60, decay=0.25, limit=250), banned)
                ms20_wide = admissible(multi_custom([a] + recent[:19], graphs, per_seed_k=60, decay=0.20, limit=300), banned)
                ms_adap = ms5 if len(history) >= 10 else ms20

                def build_sf(ms_src):
                    return list(dict.fromkeys(chain(top, fuse([(ms_src, 1.4), (co, 0.8), (nearby, 0.65), (trend, 0.45)]))))[:500]

                cands = {
                    "V2_multi5": build_sf(ms5),
                    "sf_multi10": build_sf(ms10),
                    "sf_multi15": build_sf(ms15),
                    "sf_multi20": build_sf(ms20),
                    "sf_m10_d025_k60_l250": build_sf(ms10_wide),
                    "sf_m20_d020_k60_l300": build_sf(ms20_wide),
                    "sf_adaptive_5_20": build_sf(ms_adap),
                }
                base10 = cands["V2_multi5"][:10]
                for v in VARIANTS:
                    if v != "V2_multi5" and cands[v][:10] != base10:
                        changed_all[v] += 1

                truth = (tmap.get(u, set()) & pool) - banned
                if truth:
                    n_pos += 1
                    hlen = len(history)
                    has_fav = any(x["favs"] > 0 for x in history)
                    seg_tag = "h0" if hlen == 0 else ("fav" if has_fav else "view")
                    sz_tag = "small" if len(pool) < 10000 else "large"
                    for v in VARIANTS:
                        sc = score(cands[v], truth)
                        tv = totals[v]
                        tv["ndcg10"] += sc[0]
                        tv["oracle10"] += sc[1]
                        tv["hr10"] += sc[2]
                        tv["r10"] += sc[4]
                        tv["r100"] += sc[7]
                        tv["r200"] += sc[8]
                        tv[f"ndcg_{seg_tag}"] += sc[0]
                        tv[f"cnt_{seg_tag}"] += 1
                        tv[f"ndcg_{sz_tag}"] += sc[0]
                        tv[f"cnt_{sz_tag}"] += 1
                        per_user[u][v].append(sc[0])
        del hb
        gc.collect()

    elapsed = round(time.monotonic() - t0, 1)
    rows = []
    for v in VARIANTS:
        tv = totals[v]
        r = {
            "variant": v,
            "ndcg10": round(tv["ndcg10"] / n_pos, 5),
            "ndcg10_all": round(tv["ndcg10"] / n_reqs, 5),
            "oracle10": round(tv["oracle10"] / n_pos, 5),
            "hr10": round(tv["hr10"] / n_pos, 5),
            "r10": round(tv["r10"] / n_pos, 5),
            "r100": round(tv["r100"] / n_pos, 5),
            "r200": round(tv["r200"] / n_pos, 5),
            "ndcg_h0": round(tv["ndcg_h0"] / max(1, tv["cnt_h0"]), 5),
            "ndcg_view": round(tv["ndcg_view"] / max(1, tv["cnt_view"]), 5),
            "ndcg_fav": round(tv["ndcg_fav"] / max(1, tv["cnt_fav"]), 5),
            "ndcg_small": round(tv["ndcg_small"] / max(1, tv["cnt_small"]), 5),
            "ndcg_large": round(tv["ndcg_large"] / max(1, tv["cnt_large"]), 5),
            "changed_req": changed_all[v],
        }
        if v != "V2_multi5":
            r["boot_vs_V2"] = user_bootstrap(per_user, v, "V2_multi5")
        rows.append(r)
    return {
        "days": days,
        "seconds": elapsed,
        "peak_mb": int(peak_mb),
        "requests": n_reqs,
        "pos": n_pos,
        "results": rows,
    }


def main():
    out = {}
    for d in (3, 4, 6):
        res = eval_fold(d)
        out[f"d{d}"] = res
        print(f"=== FOLD -{d}d ({res['seconds']}s, peak {res['peak_mb']}MB, pos={res['pos']}) ===", flush=True)
        for r in res["results"]:
            boot = r.get("boot_vs_V2", {})
            print(
                f"  {r['variant']:22s} NDCG={r['ndcg10']:.5f} HR10={r['hr10']:.5f} R100={r['r100']:.5f} R200={r['r200']:.5f} chg={r['changed_req']} boot={boot}",
                flush=True,
            )
    (REPO / "reports" / "stage5a_multiseed.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("DONE stage5a_multiseed!", flush=True)


if __name__ == "__main__":
    main()
