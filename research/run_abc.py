import gc
import json
import os
import pathlib
import sys
import time
from collections import defaultdict
from itertools import chain
import polars as pl

sys.stdout.reconfigure(encoding="utf-8")
repo = pathlib.Path(__file__).resolve().parent.parent
os.chdir(repo)
sys.path.insert(0, str(repo))

from src.validation import DAY, fold, C
from src.retrieval import graph, popularity, personal, multi, fuse, intent
from src.inference import admissible
from src.metrics import score

sub = repo / "artifacts" / "sub16"
hist = pl.read_parquet(sub / "hist.parquet")
msg_all = pl.read_parquet(sub / "messages.parquet")
groups = hist.partition_by(["m", "r"], include_key=True)
print("Total segments in sub16:", len(groups), flush=True)

FEAT_COLS = [
    "u", "a", "i", "label",
    "rate", "same_loc", "views", "favs", "age", "personal", "co", "msg", "multi", "trend",
    "intent_val", "b4_rank", "pm_rank", "mix_rank", "nearby_rank", "vf_rank",
    "pm_score", "mix_score", "pop_score",
    "hist_len", "user_has_fav", "pool_size", "anchor_co_deg", "anchor_rate",
    "t_age_since_fav"
]

def score_dict(parts):
    s = defaultdict(float)
    for items, w in parts:
        for j, it in enumerate(items):
            s[it] += w / (10 + j)
    return s

def eval_fold(days, dev_mod=8, save_feats=True):
    t = -days * DAY
    t0 = time.monotonic()
    blocked_map = {
        u: set(items)
        for u, items in msg_all.filter(C("first_t") < t).group_by("u").agg(C("i")).iter_rows()
    }
    ndcg = defaultdict(float)
    hr10 = defaultdict(float)
    r10 = defaultdict(float)
    r100 = defaultdict(float)
    orcl = defaultdict(float)
    subg = defaultdict(lambda: defaultdict(lambda: [0, 0.0]))
    n_pos = 0
    n_reqs = 0
    n_pairs = 0
    feats = []

    for df_g in groups:
        h_seg = df_g.drop(["m", "r"])
        past, cat, q, future = fold(h_seg, t, dev_mod)
        if not q.height:
            continue
        targets = {u: set(items) for u, items in future.group_by("u").agg(C("i")).iter_rows()}
        pool = set(cat["i"])
        users = q["u"].unique()
        p = personal(past, users, t)
        ranks = popularity(past, cat, t)
        pop = ranks["i"].to_list()
        rates = dict(ranks.select("i", "rate").iter_rows())
        pop_map = dict(ranks.select("i", "pop").iter_rows())
        loc = dict(cat.iter_rows())
        local = defaultdict(list)
        for it in pop:
            if len(local[loc[it]]) < 100:
                local[loc[it]].append(it)
        seeds = set(q["a"])
        for rows in p.values():
            seeds.update(x["i"] for x in rows[:20])
        graphs = graph(past, seeds, t, ranks, days=14)
        co_g, msg_g, vf_g = graphs

        for row in q.iter_rows(named=True):
            u, a = row["u"], row["a"]
            n_reqs += 1
            banned = (blocked_map.get(u, set()) & pool) | {a}
            truth = (targets.get(u, set()) & pool) - banned
            if not truth:
                continue
            n_pos += 1
            n_pairs += len(truth)
            history = [x for x in p[u] if x["i"] in pool and x["i"] not in banned]
            recent_items = [x["i"] for x in history]
            top_pairs = sorted([(intent(x, t), x["i"], x) for x in history], key=lambda z: (-z[0], z[1]))
            top = [it for _, it, _ in top_pairs]
            intent_map = {it: sc for sc, it, _ in top_pairs}
            trend = admissible(pop, banned, 500)
            nearby = admissible(local[loc[a]], banned, 100)
            co = admissible(co_g.get(a, []), banned)
            msg = admissible(msg_g.get(a, []), banned)
            vf = admissible(vf_g.get(a, []), banned)
            ms = admissible(multi([a] + recent_items[:4], graphs), banned)

            b4 = list(dict.fromkeys(chain(top, trend)))[:500]
            ploc_sc = score_dict([(top[:100], 4), (trend, 0.45), (nearby, 0.65)])
            ploc = sorted(ploc_sc, key=lambda i: (-ploc_sc[i], i))[:500]
            pm_sc = score_dict([(top[:100], 4), (trend, 0.45), (nearby, 0.65), (ms, 1.4)])
            pm = sorted(pm_sc, key=lambda i: (-pm_sc[i], i))[:500]
            mix_sc = score_dict([(top[:100], 4), (trend, 0.45), (nearby, 0.65), (co, 1), (msg, 1.7), (ms, 1.4), (vf, 0.5)])
            mix = sorted(mix_sc, key=lambda i: (-mix_sc[i], i))[:500]

            # Exp A: extended baseline variants
            fill_ms = fuse([(ms, 1.4), (co, 0.8), (nearby, 0.65), (trend, 0.45)])
            a_strict_fill = list(dict.fromkeys(chain(top, fill_ms)))[:500]
            a_strong_top_8 = fuse([(top[:100], 8.0), (trend, 0.45), (nearby, 0.65), (ms, 1.4)])
            a_strong_top_12 = fuse([(top[:100], 12.0), (trend, 0.45), (nearby, 0.65), (ms, 1.4)])
            fav_or_rep = [x["i"] for _, _, x in top_pairs if x["favs"] > 0 or x["views"] >= 2]
            a_fav_lock = list(dict.fromkeys(chain(fav_or_rep, pm)))[:500]
            a_top2_lock = list(dict.fromkeys(chain(top[:2], pm)))[:500]

            # Exp A_intent: continuous intent + graph
            sc_int = defaultdict(float)
            for j, it in enumerate(top[:100]):
                iv = intent_map[it]
                sc_int[it] += 0.6 * (iv / (1.0 + iv)) + 5.0 / (10 + j)
            for src, w in [(ms, 1.1), (co, 0.4), (nearby, 0.55), (trend, 0.4)]:
                for j, it in enumerate(src):
                    sc_int[it] += w / (10 + j)
            a_intent = sorted(sc_int, key=lambda i: (-sc_int[i], i))[:500]

            # Exp B: Rank Fusion B4 + personal_multi
            b_fuse_25_15 = fuse([(b4, 2.5), (pm, 1.5)])
            b_fuse_30_10 = fuse([(b4, 3.0), (pm, 1.0)])
            b_fuse_20_20 = fuse([(b4, 2.0), (pm, 2.0)])
            b_fuse_b4_mix = fuse([(b4, 3.0), (mix, 1.0)])

            # Exp C: Adaptive blending
            has_fav = any(x["favs"] > 0 for x in history)
            hlen = len(history)
            if has_fav or hlen >= 16:
                c_adapt_rule = b_fuse_30_10
                c_adapt_strict = a_strict_fill
            else:
                c_adapt_rule = pm
                c_adapt_strict = pm

            w_ms_soft = 0.55 if (has_fav or hlen >= 12) else 1.4
            c_soft = fuse([(top[:100], 4.0), (trend, 0.45), (nearby, 0.65), (ms, w_ms_soft)])

            cands = {
                "B4": b4, "personal_loc": ploc, "personal_multi": pm, "mix": mix,
                "A_strict_fill": a_strict_fill, "A_top_w8": a_strong_top_8, "A_top_w12": a_strong_top_12,
                "A_fav_lock": a_fav_lock, "A_top2_lock": a_top2_lock, "A_intent": a_intent,
                "B_b4pm_25_15": b_fuse_25_15, "B_b4pm_30_10": b_fuse_30_10, "B_b4pm_20_20": b_fuse_20_20,
                "B_b4mix_30_10": b_fuse_b4_mix,
                "C_adapt_rule": c_adapt_rule, "C_adapt_strict": c_adapt_strict, "C_soft": c_soft,
            }
            for k, items in cands.items():
                sc = score(items, truth)
                ndcg[k] += sc[0]
                orcl[k] += sc[1]
                hr10[k] += sc[2]
                r10[k] += sc[4]
                r100[k] += sc[7]

            sg_list = [
                "fav" if has_fav else "nofav",
                "h0" if hlen == 0 else ("h1_4" if hlen < 5 else ("h5_15" if hlen < 16 else "h16+")),
                "small" if len(pool) < 10000 else "large",
            ]
            for sg in sg_list:
                for k in ["B4", "personal_multi", "A_strict_fill", "B_b4pm_30_10", "C_adapt_rule", "C_soft"]:
                    subg[sg][k][0] += 1
                    subg[sg][k][1] += score(cands[k], truth)[0]

            if save_feats:
                lookup = {x["i"]: x for x in history}
                user_fav = int(has_fav)
                pool_sz = len(pool)
                co_deg = len(co_g.get(a, []))
                a_rate = rates.get(a, 0.0)
                pos_maps = [
                    {it: j + 1 for j, it in enumerate(ids[:100])}
                    for ids in [top, co, msg, ms, trend]
                ]
                ext_maps = [
                    {it: j + 1 for j, it in enumerate(ids[:100])}
                    for ids in [b4, pm, mix, nearby, vf]
                ]
                for it in mix[:100]:
                    x = lookup.get(it, {})
                    ft = x.get("favtime")
                    age_fav = (t - ft) if ft is not None else -1
                    feats.append((
                        u, a, it, int(it in truth),
                        rates[it], int(loc[it] == loc[a]),
                        x.get("views", 0), x.get("favs", 0), t - x.get("t", t + 1),
                        *(mp.get(it, 101) for mp in pos_maps),
                        intent_map.get(it, 0.0),
                        *(mp.get(it, 101) for mp in ext_maps),
                        pm_sc.get(it, 0.0), mix_sc.get(it, 0.0), pop_map.get(it, 0.0),
                        hlen, user_fav, pool_sz, co_deg, a_rate, age_fav
                    ))
    dt = time.monotonic() - t0
    print(f"\n=== SUB16 DAY -{days} (dev_mod={dev_mod}, reqs={n_reqs}, pos={n_pos}, pairs={n_pairs}, {dt:.1f}s) ===", flush=True)
    for k in sorted(ndcg, key=lambda x: -ndcg[x]):
        print(f"  {k:16s} NDCG@10={ndcg[k]/n_pos:.5f} (dB4={(ndcg[k]-ndcg['B4'])/n_pos:+.5f}) HR10={hr10[k]/n_pos:.5f} R10={r10[k]/n_pos:.5f} R100={r100[k]/n_pos:.5f} Orcl={orcl[k]/n_pos:.5f}")
    print("  Subgroups NDCG@10:")
    for sg in sorted(subg):
        cnt = subg[sg]["B4"][0]
        vals = " | ".join(f"{k}={subg[sg][k][1]/cnt:.4f}" for k in ["B4", "personal_multi", "A_strict_fill", "B_b4pm_30_10", "C_adapt_rule", "C_soft"])
        print(f"    {sg:6s} (n={cnt:4d}): {vals}")

    if save_feats and feats:
        fpath = sub / f"feats_d{days}_m{dev_mod}.parquet"
        pl.DataFrame(feats, schema=FEAT_COLS, orient="row").write_parquet(fpath)
        print(f"Saved {len(feats)} feature rows to {fpath.name}", flush=True)
    gc.collect()
    return {k: ndcg[k]/n_pos for k in ndcg}

res = {}
res["train5"] = eval_fold(5, dev_mod=2, save_feats=True)
res["dev3"] = eval_fold(3, dev_mod=8, save_feats=True)
(sub / "exp_abc_results.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
print("ALL DONE!", flush=True)
