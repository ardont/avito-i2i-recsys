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
from catboost import CatBoostRanker, Pool

sys.stdout.reconfigure(encoding="utf-8")
repo = pathlib.Path(__file__).resolve().parent.parent
os.chdir(repo)
sys.path.insert(0, str(repo))

from src.validation import DAY, fold, C
from src.retrieval import graph, popularity, personal, multi, fuse, intent
from src.inference import admissible
from src.metrics import score

sub4 = repo / "artifacts" / "sub4"
tr = pl.read_parquet(sub4 / "feats_d5_m2.parquet")
dv = pl.read_parquet(sub4 / "feats_d3_m8.parquet")
raw_labels_d3 = json.loads((sub4 / "labels_d3_m8.json").read_text(encoding="utf-8"))
labels_d3 = {tuple(map(int, k.split("_"))): set(v) for k, v in raw_labels_d3.items()}

RICH_25 = [
    "rate", "same_loc", "views", "favs", "age", "personal", "co", "msg", "multi", "trend",
    "intent_val", "b4_rank", "pm_rank", "mix_rank", "nearby_rank", "vf_rank",
    "pm_score", "mix_score", "pop_score",
    "hist_len", "user_has_fav", "pool_size", "anchor_co_deg", "anchor_rate", "t_age_since_fav"
]

# 1. Fit/load YetiRank and PairLogit on train5
yeti_path = sub4 / "ranker_yeti.cbm"
if not yeti_path.exists():
    tr_q = tr.with_columns((pl.col("u").cast(pl.Int64) * 10_000_000_000 + pl.col("a").cast(pl.Int64)).alias("qid")).sort(["qid", "i"])
    pos_q = tr_q.group_by("qid").agg(pl.col("label").sum().alias("s")).filter(pl.col("s") > 0).select("qid")
    tr_rank = tr_q.join(pos_q, on="qid", how="semi").sort(["qid", "i"])
    pool_tr = Pool(tr_rank.select(RICH_25).to_numpy(), tr_rank["label"].to_numpy(), group_id=tr_rank["qid"].to_numpy())
    m_yeti = CatBoostRanker(iterations=250, depth=6, learning_rate=0.06, l2_leaf_reg=8, loss_function="YetiRank", thread_count=4, random_seed=42, allow_writing_files=False, verbose=0)
    m_yeti.fit(pool_tr)
    m_yeti.save_model(str(yeti_path))
else:
    m_yeti = CatBoostRanker().load_model(str(yeti_path))

m_pair = CatBoostRanker().load_model(str(sub4 / "ranker_pair.cbm"))

def eval_df_preds(df_eval, labels_map, pred_yeti, pred_pair):
    df_e = df_eval.with_columns([
        pl.Series("p_yeti", pred_yeti),
        pl.Series("p_pair", pred_pair),
    ])
    # Rank expressions inside each (u, a)
    df_e = df_e.with_columns([
        pl.col("b4_rank").rank(method="ordinal", descending=False).over(["u", "a"]).alias("r_b4"),
        pl.col("pm_rank").rank(method="ordinal", descending=False).over(["u", "a"]).alias("r_pm"),
        pl.col("p_yeti").rank(method="ordinal", descending=True).over(["u", "a"]).alias("r_yeti"),
        pl.col("p_pair").rank(method="ordinal", descending=True).over(["u", "a"]).alias("r_pair"),
        (pl.when(pl.col("personal") <= 100).then(pl.col("personal")).otherwise(101 + pl.col("pm_rank"))).rank(method="ordinal", descending=False).over(["u", "a"]).alias("r_strict"),
    ])
    out = {}
    n_pos = len(labels_map)
    configs = {
        "B4_in_mix": pl.lit(1.0) / (9.0 + pl.col("r_b4")),
        "PM_in_mix": pl.lit(1.0) / (9.0 + pl.col("r_pm")),
        "Strict_in_mix": pl.lit(1.0) / (9.0 + pl.col("r_strict")),
        "Ranker_Yeti": pl.col("p_yeti"),
        "Ranker_Pair": pl.col("p_pair"),
        "Ens_PM+Pair": pl.lit(1.2) / (9.0 + pl.col("r_pm")) + pl.lit(1.5) / (9.0 + pl.col("r_pair")),
        "Ens_PM+Yeti": pl.lit(1.0) / (9.0 + pl.col("r_pm")) + pl.lit(1.5) / (9.0 + pl.col("r_yeti")),
        "Ens_Strict+Yeti": pl.lit(1.0) / (9.0 + pl.col("r_strict")) + pl.lit(1.5) / (9.0 + pl.col("r_yeti")),
        "Ens_Strict+Pair": pl.lit(1.0) / (9.0 + pl.col("r_strict")) + pl.lit(1.5) / (9.0 + pl.col("r_pair")),
        "Ens_PM+Yeti+Pair": pl.lit(1.0) / (9.0 + pl.col("r_pm")) + pl.lit(1.0) / (9.0 + pl.col("r_yeti")) + pl.lit(1.0) / (9.0 + pl.col("r_pair")),
    }
    for name, expr in configs.items():
        ndcg = hr10 = r10 = r100 = 0.0
        grouped = (
            df_e.with_columns(expr.alias("_s"))
            .sort(["u", "a", "_s", "i"], descending=[False, False, True, False])
            .group_by("u", "a")
            .agg(pl.col("i"))
        )
        for u, a, items in grouped.iter_rows():
            y = labels_map[(u, a)]
            sc = score(items, y)
            ndcg += sc[0]; hr10 += sc[2]; r10 += sc[4]; r100 += sc[7]
        out[name] = dict(ndcg10=ndcg / n_pos, hr10=hr10 / n_pos, r10=r10 / n_pos, r100=r100 / n_pos)
    return out

dv_q = dv.with_columns((pl.col("u").cast(pl.Int64) * 10_000_000_000 + pl.col("a").cast(pl.Int64)).alias("qid")).sort(["qid", "i"])
pool_dv = Pool(dv_q.select(RICH_25).to_numpy(), group_id=dv_q["qid"].to_numpy())
dev3_check = eval_df_preds(dv_q, labels_d3, m_yeti.predict(pool_dv, thread_count=4), m_pair.predict(pool_dv, thread_count=4))
print("=== DEV3 LOCKED CHECK (pos=", len(labels_d3), ") ===", flush=True)
for k, v in sorted(dev3_check.items(), key=lambda x: -x[1]["ndcg10"]):
    print(f"  {k:20s} NDCG@10={v['ndcg10']:.5f} HR10={v['hr10']:.5f} R10={v['r10']:.5f} R100={v['r100']:.5f}")

# 2. Now evaluate ONCE on untouched independent fold val2 (day -2, dev_mod=8)
FEAT_COLS = ["u", "a", "i", "label"] + RICH_25
def score_dict(parts):
    s = defaultdict(float)
    for items, w in parts:
        for j, it in enumerate(items):
            s[it] += w / (10 + j)
    return s

msg_all = pl.read_parquet(sub4 / "messages.parquet")
bucket_dirs = sorted((sub4 / "hist").glob("b=*"))
t = -2 * DAY
t0 = time.monotonic()
blocked_map = {u: set(items) for u, items in msg_all.filter(C("first_t") < t).group_by("u").agg(C("i")).iter_rows()}
ndcg_h = defaultdict(float); hr10_h = defaultdict(float); r10_h = defaultdict(float); r100_h = defaultdict(float)
labels_v2 = {}
feats_v2 = []
n_reqs = n_pos = n_pairs = 0

for bdir in bucket_dirs:
    hb = pl.scan_parquet(str(bdir / "*.parquet"), hive_partitioning=False).collect(engine="streaming")
    for df_g in hb.partition_by(["m", "r"], include_key=False):
        past, cat, q, future = fold(df_g, t, 8)
        if not q.height: continue
        targets = {u: set(items) for u, items in future.group_by("u").agg(C("i")).iter_rows()}
        pool = set(cat["i"]); users = q["u"].unique()
        p = personal(past, users, t); ranks = popularity(past, cat, t)
        pop = ranks["i"].to_list()
        rates = dict(ranks.select("i", "rate").iter_rows())
        pop_map = dict(ranks.select("i", "pop").iter_rows())
        loc = dict(cat.iter_rows())
        local = defaultdict(list)
        for it in pop:
            if len(local[loc[it]]) < 100: local[loc[it]].append(it)
        seeds = set(q["a"])
        for rows in p.values(): seeds.update(x["i"] for x in rows[:20])
        graphs = graph(past, seeds, t, ranks, days=14)
        co_g, msg_g, vf_g = graphs
        for row in q.iter_rows(named=True):
            u, a = row["u"], row["a"]
            n_reqs += 1
            banned = (blocked_map.get(u, set()) & pool) | {a}
            truth = (targets.get(u, set()) & pool) - banned
            if not truth: continue
            n_pos += 1; n_pairs += len(truth)
            labels_v2[(u, a)] = truth
            history = [x for x in p[u] if x["i"] in pool and x["i"] not in banned]
            recent_items = [x["i"] for x in history]
            top_pairs = sorted([(intent(x, t), x["i"], x) for x in history], key=lambda z: (-z[0], z[1]))
            top = [it for _, it, _ in top_pairs]
            intent_map = {it: sc for sc, it, _ in top_pairs}
            trend = admissible(pop, banned, 500); nearby = admissible(local[loc[a]], banned, 100)
            co = admissible(co_g.get(a, []), banned); msg = admissible(msg_g.get(a, []), banned); vf = admissible(vf_g.get(a, []), banned)
            ms = admissible(multi([a] + recent_items[:4], graphs), banned)
            b4 = list(dict.fromkeys(chain(top, trend)))[:500]
            pm_sc = score_dict([(top[:100], 4), (trend, 0.45), (nearby, 0.65), (ms, 1.4)])
            pm = sorted(pm_sc, key=lambda i: (-pm_sc[i], i))[:500]
            mix_sc = score_dict([(top[:100], 4), (trend, 0.45), (nearby, 0.65), (co, 1), (msg, 1.7), (ms, 1.4), (vf, 0.5)])
            mix = sorted(mix_sc, key=lambda i: (-mix_sc[i], i))[:500]
            fill_ms = fuse([(ms, 1.4), (co, 0.8), (nearby, 0.65), (trend, 0.45)])
            a_strict = list(dict.fromkeys(chain(top, fill_ms)))[:500]
            fav_or_rep = [x["i"] for _, _, x in top_pairs if x["favs"] > 0 or x["views"] >= 2]
            a_fav_lock = list(dict.fromkeys(chain(fav_or_rep, pm)))[:500]
            sc_int = defaultdict(float)
            for j, it in enumerate(top[:100]):
                iv = intent_map[it]; sc_int[it] += 0.6 * (iv / (1.0 + iv)) + 5.0 / (10 + j)
            for src, w in [(ms, 1.1), (co, 0.4), (nearby, 0.55), (trend, 0.4)]:
                for j, it in enumerate(src): sc_int[it] += w / (10 + j)
            a_intent = sorted(sc_int, key=lambda i: (-sc_int[i], i))[:500]
            has_fav = any(x["favs"] > 0 for x in history)
            c_adapt_fav = a_fav_lock if has_fav else pm

            for k, items in [("B4", b4), ("personal_multi", pm), ("A_strict_fill", a_strict), ("A_fav_lock", a_fav_lock), ("A_intent", a_intent), ("C_adapt_fav", c_adapt_fav), ("mix", mix)]:
                sc = score(items, truth)
                ndcg_h[k] += sc[0]; hr10_h[k] += sc[2]; r10_h[k] += sc[4]; r100_h[k] += sc[7]

            lookup = {x["i"]: x for x in history}; hlen = len(history); user_fav = int(has_fav)
            pool_sz = len(pool); co_deg = len(co_g.get(a, [])); a_rate = rates.get(a, 0.0)
            pos_maps = [{it: j + 1 for j, it in enumerate(ids[:100])} for ids in [top, co, msg, ms, trend]]
            ext_maps = [{it: j + 1 for j, it in enumerate(ids[:100])} for ids in [b4, pm, mix, nearby, vf]]
            for it in mix[:100]:
                x = lookup.get(it, {}); ft = x.get("favtime"); age_fav = (t - ft) if ft is not None else -1
                feats_v2.append((
                    u, a, it, int(it in truth), rates[it], int(loc[it] == loc[a]),
                    x.get("views", 0), x.get("favs", 0), t - x.get("t", t + 1),
                    *(mp.get(it, 101) for mp in pos_maps), intent_map.get(it, 0.0),
                    *(mp.get(it, 101) for mp in ext_maps), pm_sc.get(it, 0.0), mix_sc.get(it, 0.0), pop_map.get(it, 0.0),
                    hlen, user_fav, pool_sz, co_deg, a_rate, age_fav
                ))
    del hb; gc.collect()

v2_df = pl.DataFrame(feats_v2, schema=FEAT_COLS, orient="row").with_columns((pl.col("u").cast(pl.Int64) * 10_000_000_000 + pl.col("a").cast(pl.Int64)).alias("qid")).sort(["qid", "i"])
v2_df.write_parquet(sub4 / "feats_d2_m8.parquet")
pool_v2 = Pool(v2_df.select(RICH_25).to_numpy(), group_id=v2_df["qid"].to_numpy())
v2_ml = eval_df_preds(v2_df, labels_v2, m_yeti.predict(pool_v2, thread_count=4), m_pair.predict(pool_v2, thread_count=4))
v2_heur = {k: dict(ndcg10=ndcg_h[k]/n_pos, hr10=hr10_h[k]/n_pos, r10=r10_h[k]/n_pos, r100=r100_h[k]/n_pos) for k in ndcg_h}
combined = {**v2_heur, **v2_ml}
print(f"\n=== UNTOUCHED INDEPENDENT VAL2 (DAY -2, reqs={n_reqs}, pos={n_pos}, pairs={n_pairs}, {time.monotonic()-t0:.1f}s) ===", flush=True)
for k, v in sorted(combined.items(), key=lambda x: -x[1]["ndcg10"]):
    print(f"  {k:20s} NDCG@10={v['ndcg10']:.5f} HR10={v['hr10']:.5f} R10={v['r10']:.5f} R100={v['r100']:.5f}")

(sub4 / "val2_results.json").write_text(json.dumps({"dev3_check": dev3_check, "val2": combined, "stats_val2": {"reqs": n_reqs, "pos": n_pos, "pairs": n_pairs}}, indent=2), encoding="utf-8")
