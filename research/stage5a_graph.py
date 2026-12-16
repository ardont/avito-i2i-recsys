"""Stage 5A-2: Graph Structure & Directed Channel Experiments (sub4 -3d and -6d).
Tests:
- G0_base: step=6, k=100, raw sequence (Strict Fill V2)
- G1_step12: step=12, k=100, raw
- G2_step20: step=20, k=100, raw
- G3_col_step12_k100: consecutive-(u,i) collapsed, step=12, k=100
- G4_col_step12_k200: consecutive-(u,i) collapsed, step=12, k=200
- G5_col_step12_k300: consecutive-(u,i) collapsed, step=12, k=300
- G6_dir_sep_fill: G4 + separate v2m/f2m channels in multi + fill_pool
Records full metrics, segment breakdown (h0, view, fav), peak RAM, time, changed requests, bootstrap.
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
from src.retrieval import popularity, personal, fuse, intent
from src.inference import admissible
from src.metrics import score

sub4 = REPO / "artifacts" / "sub4"
msg_all = pl.read_parquet(sub4 / "messages.parquet")
bucket_dirs = sorted((sub4 / "hist").glob("b=*"))
proc = psutil.Process()


def build_graph_exp(h, seeds, t, cat, max_step=6, k=100, collapse=False, split_msg=False, days=14):
    if not seeds or h.height < 2:
        return ({}, {}, {}, {}) if split_msg else ({}, {}, {})
    x = h.filter(C("t") >= t - days * DAY).select("u", "i", "t", "e").sort(["u", "t", "i", "e"])
    if collapse and x.height >= 2:
        # Collapse consecutive repeat interactions by same user on same item into one streak event
        x = (
            x.with_columns(
                ((C("u") != C("u").shift(1).fill_null(-1)) | (C("i") != C("i").shift(1).fill_null(-1)))
                .cast(pl.Int32)
                .cum_sum()
                .alias("run_id")
            )
            .group_by("run_id", maintain_order=True)
            .agg(
                C("u").first(),
                C("i").first(),
                C("t").max(),
                C("e").max(),
            )
            .drop("run_id")
        )
    x = x.with_columns(seed=C("i").is_in(pl.Series(list(seeds), dtype=pl.Int32).implode()))

    pieces = []
    for step in range(1, max_step + 1):
        if step >= len(x):
            break
        a = x.slice(0, len(x) - step)
        b = x.slice(step)
        pairs = a.hstack(b.rename({c: c + "2" for c in b.columns})).filter(
            (C("u") == C("u2"))
            & (C("i") != C("i2"))
            & ((C("t2") - C("t")) <= DAY)
            & (C("seed") | C("seed2"))
        )
        if pairs.is_empty():
            continue
        for rev in (False, True):
            s, d = ("2", "") if rev else ("", "2")
            y = pairs.filter(C("seed" + s) & (C("e" + s) < 2))
            if y.is_empty():
                continue
            dt = C("t2") - C("t")
            weight = ((-dt / 7200).exp() + 0.08) * ((C("t2") - t) / (7 * DAY)).exp()
            cols = [
                C("u"),
                C("i" + s).alias("a"),
                C("i" + d).alias("i"),
                (weight * (1 + 2 * (C("e" + d) == 1).cast(pl.Int32))).alias("co"),
                (weight * (C("e2") == 1) * (C("e") == 0) * (dt > 0) * int(not rev)).alias("fav"),
            ]
            if split_msg:
                cols.append((weight * (C("e") == 0) * (C("e2") == 2) * (dt > 0) * int(not rev)).alias("v2m"))
                cols.append((weight * (C("e") == 1) * (C("e2") == 2) * (dt > 0) * int(not rev)).alias("f2m"))
            else:
                cols.append((weight * (1 + 2 * (C("e") == 1).cast(pl.Int32)) * (C("e2") == 2) * (dt > 0) * int(not rev)).alias("msg"))
            pieces.append(y.select(cols))
    if not pieces:
        return ({}, {}, {}, {}) if split_msg else ({}, {}, {})

    chan_names = ["co", "v2m", "f2m", "fav"] if split_msg else ["co", "msg", "fav"]
    edges = (
        pl.concat(pieces)
        .group_by("a", "i", "u")
        .agg(*(C(c).max() for c in chan_names))
        .group_by("a", "i")
        .agg(*(C(c).sum() for c in chan_names), pl.len().alias("n"))
        .join(cat.select("i", "buyers"), on="i")
    )
    del pieces, x

    out = []
    for name in chan_names:
        scores = (
            edges.filter(C(name) > 0)
            .with_columns(score=C(name) * (C("n") / (C("n") + 2)) / (C("buyers") + 10).pow(0.45))
            .sort(["a", "score", "i"], descending=[False, True, False])
            .group_by("a", maintain_order=True)
            .agg(C("i").head(k))
        )
        out.append(dict(scores.iter_rows()))
    return tuple(out)


def multi_gen(seeds, graphs, chan_w=(1.0, 1.8, 0.7), per_seed=40, decay=0.35, limit=150):
    return fuse(
        [
            (g.get(i, [])[:per_seed], w / (1 + j * decay))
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


CONFIGS = [
    ("G0_base_s6_k100", dict(max_step=6, k=100, collapse=False, split_msg=False)),
    ("G1_s12_k100", dict(max_step=12, k=100, collapse=False, split_msg=False)),
    ("G2_s20_k100", dict(max_step=20, k=100, collapse=False, split_msg=False)),
    ("G3_col_s12_k100", dict(max_step=12, k=100, collapse=True, split_msg=False)),
    ("G4_col_s12_k200", dict(max_step=12, k=200, collapse=True, split_msg=False)),
    ("G5_col_s12_k300", dict(max_step=12, k=300, collapse=True, split_msg=False)),
    ("G6_dir_sep_k200", dict(max_step=12, k=200, collapse=True, split_msg=True)),
]


def eval_fold(days: int):
    t = -days * DAY
    t0 = time.monotonic()
    blocked_map = {
        u: set(items)
        for u, items in msg_all.filter(C("first_t") < t).group_by("u").agg(C("i")).iter_rows()
    }
    all_names = [c[0] for c in CONFIGS] + ["G6_m10_dir_fill"]
    totals = {v: defaultdict(float) for v in all_names}
    per_user = defaultdict(lambda: defaultdict(list))
    changed_all = defaultdict(int)
    graph_time = defaultdict(float)
    peak_mb = defaultdict(int)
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

            seeds = set(q["a"])
            for row in q.iter_rows(named=True):
                u, a = row["u"], row["a"]
                banned = (blocked_map.get(u, set()) & pool) | {a}
                hist_items = [x["i"] for x in p[u] if x["i"] in pool and x["i"] not in banned]
                seeds.update(hist_items[:9])

            built = {}
            for cname, kw in CONFIGS:
                ts = time.monotonic()
                built[cname] = build_graph_exp(past, seeds, t, ranks, **kw)
                graph_time[cname] += time.monotonic() - ts
                peak_mb[cname] = max(peak_mb[cname], proc.memory_info().rss // (1024 * 1024))

            for row in q.iter_rows(named=True):
                u, a = row["u"], row["a"]
                n_reqs += 1
                banned = (blocked_map.get(u, set()) & pool) | {a}
                history = [x for x in p[u] if x["i"] in pool and x["i"] not in banned]
                recent = [x["i"] for x in history]
                top = [x["i"] for x in sorted(history, key=lambda x: -intent(x, t))]
                trend = admissible(pop, banned, 500)
                nearby = admissible(local[loc[a]], banned, 100)

                preds = {}
                for cname, kw in CONFIGS:
                    gs = built[cname]
                    co = admissible(gs[0].get(a, []), banned)
                    if kw["split_msg"]:
                        # gs = (co, v2m, f2m, fav)
                        ms = admissible(multi_gen([a] + recent[:4], gs, chan_w=(1.0, 1.4, 2.5, 0.7)), banned)
                        preds[cname] = list(dict.fromkeys(chain(top, fuse([(ms, 1.4), (co, 0.8), (nearby, 0.65), (trend, 0.45)]))))[:500]
                        if cname == "G6_dir_sep_k200":
                            v2m = admissible(gs[1].get(a, []), banned)
                            f2m = admissible(gs[2].get(a, []), banned)
                            ms10 = admissible(multi_gen([a] + recent[:9], gs, chan_w=(1.0, 1.4, 2.5, 0.7), per_seed=60, decay=0.25, limit=250), banned)
                            preds["G6_m10_dir_fill"] = list(dict.fromkeys(chain(
                                top,
                                fuse([(ms10, 1.4), (f2m, 0.9), (v2m, 0.5), (co, 0.7), (nearby, 0.65), (trend, 0.45)])
                            )))[:500]
                    else:
                        ms = admissible(multi_gen([a] + recent[:4], gs), banned)
                        preds[cname] = list(dict.fromkeys(chain(top, fuse([(ms, 1.4), (co, 0.8), (nearby, 0.65), (trend, 0.45)]))))[:500]

                base10 = preds["G0_base_s6_k100"][:10]
                for v in all_names:
                    if v != "G0_base_s6_k100" and preds[v][:10] != base10:
                        changed_all[v] += 1

                truth = (tmap.get(u, set()) & pool) - banned
                if truth:
                    n_pos += 1
                    hlen = len(history)
                    has_fav = any(x["favs"] > 0 for x in history)
                    seg_tag = "h0" if hlen == 0 else ("fav" if has_fav else "view")
                    for v in all_names:
                        sc = score(preds[v], truth)
                        tv = totals[v]
                        tv["ndcg10"] += sc[0]
                        tv["oracle10"] += sc[1]
                        tv["hr10"] += sc[2]
                        tv["r10"] += sc[4]
                        tv["r100"] += sc[7]
                        tv["r200"] += sc[8]
                        tv[f"ndcg_{seg_tag}"] += sc[0]
                        tv[f"cnt_{seg_tag}"] += 1
                        per_user[u][v].append(sc[0])
            del built
        del hb
        gc.collect()

    rows = []
    for v in all_names:
        tv = totals[v]
        gkey = "G6_dir_sep_k200" if v == "G6_m10_dir_fill" else v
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
            "changed_req": changed_all[v],
            "graph_sec": round(graph_time[gkey], 1),
            "peak_mb": peak_mb[gkey],
        }
        if v != "G0_base_s6_k100":
            r["boot_vs_V2"] = user_bootstrap(per_user, v, "G0_base_s6_k100")
        rows.append(r)
    return {"days": days, "seconds": round(time.monotonic() - t0, 1), "requests": n_reqs, "pos": n_pos, "results": rows}


def main():
    out = {}
    for d in (3, 6):
        res = eval_fold(d)
        out[f"d{d}"] = res
        print(f"=== GRAPH EXP -{d}d ({res['seconds']}s, pos={res['pos']}) ===", flush=True)
        for r in res["results"]:
            print(
                f"  {r['variant']:18s} NDCG={r['ndcg10']:.5f} HR10={r['hr10']:.5f} R100={r['r100']:.5f} R200={r['r200']:.5f} "
                f"h0={r['ndcg_h0']:.4f} view={r['ndcg_view']:.4f} g={r['graph_sec']}s pk={r['peak_mb']}MB chg={r['changed_req']} boot={r.get('boot_vs_V2')}",
                flush=True,
            )
    (REPO / "reports" / "stage5a_graph.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("DONE stage5a_graph!", flush=True)


if __name__ == "__main__":
    main()
