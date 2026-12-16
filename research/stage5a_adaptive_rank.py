"""Stage 5.2 + Stage 5A-3:
1. Full 6-group Segmented Evaluation (hist=0, 1-3, 4-9, >=10, view_only, has_fav) + T=0 exact bin shares + auxiliary T=0 reweighted diagnostic.
2. Cheap Adaptive Mathematical Ranking (continuous numeric graph scores, fav-to-msg vs view-to-msg, popularity norm tuning, recency boost, weak vs rich history regimes, Multi20 retrieval + Multi5 ranking) on sub4 (-3d, -4d, -6d).
"""
import gc
import json
import math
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

from src.validation import CACHE, DAY, K, RAW, C, fold, load_bucket, queries
from src.retrieval import graph as graph_v2, popularity, personal, multi as multi_v2, fuse, intent
from src.inference import admissible
from src.metrics import score

sub4 = REPO / "artifacts" / "sub4"
msg_all = pl.read_parquet(sub4 / "messages.parquet")
msg_full = pl.read_parquet(CACHE / "messages.parquet")
bucket_dirs = sorted((sub4 / "hist").glob("b=*"))
proc = psutil.Process()


def t0_hist_bins():
    req = queries(pl.read_parquet(RAW / "requests.parquet"))
    bins = defaultdict(int)
    for b in range(48):
        cat = load_bucket("catalog", b)
        keys = req.join(cat.select(C("i").alias("a"), *K), on="a")
        if keys.is_empty():
            continue
        h = load_bucket("history", b).join(keys.select(K).unique(), on=K, how="semi")
        bmap = {
            u: set(items)
            for u, items in msg_full.filter(C("first_t") < 0)
            .join(keys.select("u").unique(), on="u", how="semi")
            .group_by("u").agg(C("i")).iter_rows()
        }
        hs = h.partition_by(K, as_dict=True, include_key=False)
        cats = cat.partition_by(K, as_dict=True, include_key=False)
        for key, qseg in keys.partition_by(K, as_dict=True, include_key=False).items():
            pool = set(cats.pop(key)["i"])
            hseg = hs.get(key)
            p = personal(hseg, qseg["u"].unique(), 0) if hseg is not None else defaultdict(list)
            for row in qseg.iter_rows(named=True):
                u, a = row["u"], row["a"]
                banned = (bmap.get(u, set()) & pool) | {a}
                hl = sum(1 for x in p[u] if x["i"] in pool and x["i"] not in banned)
                bins["tot"] += 1
                if hl == 0:
                    bins["h0"] += 1
                elif hl <= 3:
                    bins["h1_3"] += 1
                elif hl <= 9:
                    bins["h4_9"] += 1
                else:
                    bins["h10p"] += 1
        del cat, h, hs, cats
        gc.collect()
    tot = bins["tot"]
    return {k: round(bins[k] / tot, 4) for k in ("h0", "h1_3", "h4_9", "h10p")}


def build_numeric_graph(h, seeds, t, cat, max_step=12, k=200, collapse=True, pop_exp=0.45, days=14):
    """Returns dict[seed] -> list of (item, score_co, score_v2m, score_f2m, score_vf, n_users) sorted by max channel score."""
    empty_maps = {"co": {}, "v2m": {}, "f2m": {}, "vf": {}}
    if not seeds or h.height < 2:
        return ({}, {}, {}, {}), empty_maps
    x = h.filter(C("t") >= t - days * DAY).select("u", "i", "t", "e").sort(["u", "t", "i", "e"])
    if collapse and x.height >= 2:
        x = (
            x.with_columns(
                ((C("u") != C("u").shift(1).fill_null(-1)) | (C("i") != C("i").shift(1).fill_null(-1)))
                .cast(pl.Int32).cum_sum().alias("run_id")
            )
            .group_by("run_id", maintain_order=True)
            .agg(C("u").first(), C("i").first(), C("t").max(), C("e").max())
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
            (C("u") == C("u2")) & (C("i") != C("i2")) & ((C("t2") - C("t")) <= DAY) & (C("seed") | C("seed2"))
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
            pieces.append(y.select(
                C("u"),
                C("i" + s).alias("a"),
                C("i" + d).alias("i"),
                (weight * (1 + 2 * (C("e" + d) == 1).cast(pl.Int32))).alias("co"),
                (weight * (C("e") == 0) * (C("e2") == 2) * (dt > 0) * int(not rev)).alias("v2m"),
                (weight * (C("e") == 1) * (C("e2") == 2) * (dt > 0) * int(not rev)).alias("f2m"),
                (weight * (C("e2") == 1) * (C("e") == 0) * (dt > 0) * int(not rev)).alias("vf"),
            ))
    if not pieces:
        return ({}, {}, {}, {}), empty_maps

    edges = (
        pl.concat(pieces)
        .group_by("a", "i", "u")
        .agg(C("co", "v2m", "f2m", "vf").max())
        .group_by("a", "i")
        .agg(C("co", "v2m", "f2m", "vf").sum(), pl.len().alias("n"))
        .join(cat.select("i", "buyers"), on="i")
        .with_columns(denom=(C("n") / (C("n") + 2)) / (C("buyers") + 10).pow(pop_exp))
        .with_columns(
            sc_co=C("co") * C("denom"),
            sc_v2m=C("v2m") * C("denom"),
            sc_f2m=C("f2m") * C("denom"),
            sc_vf=C("vf") * C("denom"),
        )
    )
    del pieces, x

    # Return numeric score maps: dict[a][i] = float, AND top-k ordered lists per channel
    out_lists = []
    out_maps = {}
    for ch, sc_col in [("co", "sc_co"), ("v2m", "sc_v2m"), ("f2m", "sc_f2m"), ("vf", "sc_vf")]:
        df = (
            edges.filter(C(ch) > 0)
            .sort(["a", sc_col, "i"], descending=[False, True, False])
            .group_by("a", maintain_order=True)
            .agg(C("i").head(k), C(sc_col).head(k))
        )
        ch_list = {}
        ch_map = {}
        for a_id, items, vals in df.iter_rows():
            ch_list[a_id] = items
            ch_map[a_id] = dict(zip(items, vals))
        out_lists.append(ch_list)
        out_maps[ch] = ch_map
    return tuple(out_lists), out_maps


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


MODELS = [
    "V2_baseline",
    "M1_col_s12_k200",
    "M2_num_fill",
    "M3_pop065_num",
    "M4_compete_weak1",
    "M5_dual_m20_m5",
    "M6_regime_num",
]
GROUPS = ["h0", "h1_3", "h4_9", "h10p", "view_only", "has_fav"]


def eval_fold(days: int, t0_bins: dict):
    t = -days * DAY
    t0 = time.monotonic()
    blocked_map = {
        u: set(items)
        for u, items in msg_all.filter(C("first_t") < t).group_by("u").agg(C("i")).iter_rows()
    }
    totals = {m: defaultdict(float) for m in MODELS}
    seg_stats = {m: {g: defaultdict(float) for g in GROUPS} for m in MODELS}
    req_groups = defaultdict(int)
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
            pop_map = dict(ranks.select("i", "pop").iter_rows())
            rate_map = dict(ranks.select("i", "rate").iter_rows())
            max_pop = max(pop_map.values()) if pop_map else 1.0
            loc = dict(cat.iter_rows())
            local = defaultdict(list)
            for i in pop:
                if len(local[loc[i]]) < 100:
                    local[loc[i]].append(i)

            seeds5 = set(q["a"])
            seeds20 = set(q["a"])
            for row in q.iter_rows(named=True):
                u, a = row["u"], row["a"]
                banned = (blocked_map.get(u, set()) & pool) | {a}
                hist_items = [x["i"] for x in p[u] if x["i"] in pool and x["i"] not in banned]
                seeds5.update(hist_items[:4])
                seeds20.update(hist_items[:19])

            g_v2 = graph_v2(past, seeds5, t, ranks, k=100, days=14)
            g_col45_lists, g_col45_maps = build_numeric_graph(past, seeds20, t, ranks, max_step=12, k=200, collapse=True, pop_exp=0.45)
            g_col65_lists, g_col65_maps = build_numeric_graph(past, seeds20, t, ranks, max_step=12, k=200, collapse=True, pop_exp=0.65)

            for row in q.iter_rows(named=True):
                u, a = row["u"], row["a"]
                n_reqs += 1
                banned = (blocked_map.get(u, set()) & pool) | {a}
                history = [x for x in p[u] if x["i"] in pool and x["i"] not in banned]
                hlen = len(history)
                has_fav = any(x["favs"] > 0 for x in history)
                hbin = "h0" if hlen == 0 else ("h1_3" if hlen <= 3 else ("h4_9" if hlen <= 9 else "h10p"))
                req_groups[hbin] += 1
                if hlen > 0:
                    req_groups["has_fav" if has_fav else "view_only"] += 1

                recent = [x["i"] for x in history]
                top_pairs = sorted([(intent(x, t), x["i"], x) for x in history], key=lambda z: (-z[0], z[1]))
                top = [it for _, it, _ in top_pairs]
                top_set = set(top)
                intent_map = {it: sc for sc, it, _ in top_pairs}
                info_map = {x["i"]: x for x in history}
                trend = admissible(pop, banned, 500)
                nearby = admissible(local[loc[a]], banned, 100)

                # V2 baseline
                co_v2 = admissible(g_v2[0].get(a, []), banned)
                ms_v2 = admissible(multi_v2([a] + recent[:4], g_v2), banned)
                m_v2 = list(dict.fromkeys(chain(top, fuse([(ms_v2, 1.4), (co_v2, 0.8), (nearby, 0.65), (trend, 0.45)]))))[:500]

                # M1: collapsed s12 k200 with merged msg equivalent
                # g_col45_lists = (co, v2m, f2m, vf)
                co45 = admissible(g_col45_lists[0].get(a, []), banned)
                v2m45 = admissible(g_col45_lists[1].get(a, []), banned)
                f2m45 = admissible(g_col45_lists[2].get(a, []), banned)
                ms5_col = fuse(
                    [
                        (admissible(g.get(s, [])[:40], banned), w / (1 + j * 0.35))
                        for j, s in enumerate([a] + recent[:4])
                        for g, w in zip(g_col45_lists, (1.0, 1.2, 2.4, 0.7))
                    ],
                    150,
                )
                m1 = list(dict.fromkeys(chain(top, fuse([(ms5_col, 1.4), (co45, 0.8), (nearby, 0.65), (trend, 0.45)]))))[:500]

                # Helper to compute continuous numeric graph score across seeds
                def numeric_fill(g_maps, g_lists, seeds_list, pop_w=0.12, fav_mul=2.2, v2m_mul=1.5, co_mul=0.9, vf_mul=0.6):
                    sc = defaultdict(float)
                    for j, s in enumerate(seeds_list):
                        dec = 1.0 / (1.0 + 0.30 * j)
                        for ch, w in [("co", co_mul), ("v2m", v2m_mul), ("f2m", fav_mul), ("vf", vf_mul)]:
                            for it, val in g_maps[ch].get(s, {}).items():
                                if it not in banned:
                                    sc[it] += dec * w * math.log1p(val * 10.0)
                    # Add smooth loc & trend priors so low-graph or cold items stay ordered properly
                    for j, it in enumerate(nearby[:100]):
                        sc[it] += 0.65 / (10 + j)
                    for j, it in enumerate(trend[:500]):
                        sc[it] += 0.45 / (10 + j) + pop_w * rate_map.get(it, 0.0)
                    return sc

                sc45_m5 = numeric_fill(g_col45_maps, g_col45_lists, [a] + recent[:4])
                m2_rank = sorted(sc45_m5, key=lambda it: (-sc45_m5[it], it))
                m2 = list(dict.fromkeys(chain(top, m2_rank)))[:500]

                sc65_m5 = numeric_fill(g_col65_maps, g_col65_lists, [a] + recent[:4])
                m3_rank = sorted(sc65_m5, key=lambda it: (-sc65_m5[it], it))
                m3 = list(dict.fromkeys(chain(top, m3_rank)))[:500]

                # M4: Adaptive continuous competition ONLY on weak 1-view personal items (never move favs or >=2 views!)
                comp_sc = dict(sc45_m5)
                for it, p_sc in intent_map.items():
                    xi = info_map[it]
                    if xi["favs"] > 0 or xi["views"] >= 2 or (t - xi["t"]) <= 21600:
                        comp_sc[it] = 100.0 + p_sc
                    else:
                        # Single old view: blend boosted personal score + any graph corroboration
                        comp_sc[it] = sc45_m5.get(it, 0.0) + 1.8 * math.log1p(p_sc * 4.0)
                m4 = sorted(comp_sc, key=lambda it: (-comp_sc[it], it))[:500]

                # M5: Dual Multi20 for deep tail + Multi5 numeric for Top-10
                sc45_m20 = numeric_fill(g_col45_maps, g_col45_lists, [a] + recent[:19])
                m20_tail = sorted(sc45_m20, key=lambda it: (-sc45_m20[it], it))
                m5 = list(dict.fromkeys(chain(top, m2_rank[:10], m20_tail)))[:500]

                # M6: Regime-specific fill (stronger f2m/v2m/local on hist=0 vs hist>=1)
                if hlen == 0:
                    sc_reg = numeric_fill(g_col45_maps, g_col45_lists, [a], pop_w=0.25, fav_mul=2.8, v2m_mul=1.8, co_mul=0.95, vf_mul=0.7)
                    m6 = sorted(sc_reg, key=lambda it: (-sc_reg[it], it))[:500]
                elif hlen <= 3:
                    # Short history: top + strong f2m/v2m continuous rank, allowing weak stale >7d 1-view to compete
                    comp_short = dict(sc45_m5)
                    for it, p_sc in intent_map.items():
                        xi = info_map[it]
                        if xi["favs"] > 0 or xi["views"] >= 2 or (t - xi["t"]) <= 86400:
                            comp_short[it] = 100.0 + p_sc
                        else:
                            comp_short[it] = sc45_m5.get(it, 0.0) + 2.2 * math.log1p(p_sc * 4.0)
                    m6 = sorted(comp_short, key=lambda it: (-comp_short[it], it))[:500]
                else:
                    m6 = m5

                cands = {
                    "V2_baseline": m_v2,
                    "M1_col_s12_k200": m1,
                    "M2_num_fill": m2,
                    "M3_pop065_num": m3,
                    "M4_compete_weak1": m4,
                    "M5_dual_m20_m5": m5,
                    "M6_regime_num": m6,
                }
                base10 = m_v2[:10]
                for mname in MODELS:
                    if mname != "V2_baseline" and cands[mname][:10] != base10:
                        changed_all[mname] += 1

                truth = (tmap.get(u, set()) & pool) - banned
                if truth:
                    n_pos += 1
                    seen_cnt = len(truth & top_set)
                    novel_cnt = len(truth - top_set)
                    groups_for_q = [hbin, "has_fav" if has_fav else "view_only"]
                    for mname in MODELS:
                        sc = score(cands[mname], truth)
                        tm = totals[mname]
                        tm["ndcg10"] += sc[0]
                        tm["oracle10"] += sc[1]
                        tm["hr10"] += sc[2]
                        tm["r10"] += sc[4]
                        tm["r100"] += sc[7]
                        tm["r200"] += sc[8]
                        per_user[u][mname].append(sc[0])
                        for g in groups_for_q:
                            sg = seg_stats[mname][g]
                            sg["pos"] += 1
                            sg["seen_pairs"] += seen_cnt
                            sg["novel_pairs"] += novel_cnt
                            sg["ndcg10"] += sc[0]
                            sg["oracle10"] += sc[1]
                            sg["hr10"] += sc[2]
                            sg["r10"] += sc[4]
                            sg["r100"] += sc[7]
                            sg["r200"] += sc[8]
        del hb
        gc.collect()

    out_models = []
    for mname in MODELS:
        tm = totals[mname]
        # Auxiliary T=0 reweighted diagnostic across the 4 history length bins
        diag_reweight = 0.0
        w_sum = 0.0
        for hb_key in ("h0", "h1_3", "h4_9", "h10p"):
            sg = seg_stats[mname][hb_key]
            if sg["pos"] > 0:
                diag_reweight += t0_bins[hb_key] * (sg["ndcg10"] / sg["pos"])
                w_sum += t0_bins[hb_key]
        row_m = {
            "model": mname,
            "ndcg10_pos": round(tm["ndcg10"] / n_pos, 5),
            "ndcg10_all": round(tm["ndcg10"] / n_reqs, 5),
            "oracle10": round(tm["oracle10"] / n_pos, 5),
            "hr10": round(tm["hr10"] / n_pos, 5),
            "r10": round(tm["r10"] / n_pos, 5),
            "r100": round(tm["r100"] / n_pos, 5),
            "r200": round(tm["r200"] / n_pos, 5),
            "diag_t0_reweighted_ndcg": round(diag_reweight / max(1e-9, w_sum), 5),
            "changed_req": changed_all[mname],
            "segments": {
                g: {
                    "req": req_groups[g],
                    "pos": int(seg_stats[mname][g]["pos"]),
                    "ndcg10": round(seg_stats[mname][g]["ndcg10"] / max(1, seg_stats[mname][g]["pos"]), 5),
                    "r100": round(seg_stats[mname][g]["r100"] / max(1, seg_stats[mname][g]["pos"]), 5),
                    "oracle10": round(seg_stats[mname][g]["oracle10"] / max(1, seg_stats[mname][g]["pos"]), 5),
                    "novel_share": round(
                        seg_stats[mname][g]["novel_pairs"] / max(1, seg_stats[mname][g]["novel_pairs"] + seg_stats[mname][g]["seen_pairs"]),
                        4,
                    ),
                }
                for g in GROUPS
            },
        }
        if mname != "V2_baseline":
            row_m["boot_vs_V2"] = user_bootstrap(per_user, mname, "V2_baseline")
        out_models.append(row_m)
    return {"days": days, "seconds": round(time.monotonic() - t0, 1), "requests": n_reqs, "pos": n_pos, "results": out_models}


def main():
    t0_bins = t0_hist_bins()
    print("T=0 exact hist bins (all48):", t0_bins, flush=True)
    out = {"t0_bins": t0_bins, "folds": {}}
    for d in (3, 4, 6):
        res = eval_fold(d, t0_bins)
        out["folds"][f"d{d}"] = res
        print(f"=== STAGE 5A-3 ADAPTIVE -{d}d ({res['seconds']}s, pos={res['pos']}) ===", flush=True)
        for r in res["results"]:
            sg = r["segments"]
            print(
                f"  {r['model']:18s} NDCG={r['ndcg10_pos']:.5f} R100={r['r100']:.5f} T0rw={r['diag_t0_reweighted_ndcg']:.5f} "
                f"[h0={sg['h0']['ndcg10']:.4f}(n={sg['h0']['pos']}) h1-3={sg['h1_3']['ndcg10']:.4f}(n={sg['h1_3']['pos']}) "
                f"h4-9={sg['h4_9']['ndcg10']:.4f} h10+={sg['h10p']['ndcg10']:.4f} view={sg['view_only']['ndcg10']:.4f}] "
                f"boot={r.get('boot_vs_V2')}",
                flush=True,
            )
    (REPO / "reports" / "stage5a_adaptive_rank.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("DONE stage5a_adaptive_rank!", flush=True)


if __name__ == "__main__":
    main()
