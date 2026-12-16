import json
import os
import pathlib
import sys
import time
from collections import defaultdict
import numpy as np
import polars as pl
from catboost import CatBoostClassifier, CatBoostRanker, Pool

sys.stdout.reconfigure(encoding="utf-8")
repo = pathlib.Path(__file__).resolve().parent.parent
os.chdir(repo)
sys.path.insert(0, str(repo))

from src.validation import DAY, fold, C
from src.retrieval import fuse
from src.metrics import score

sub = repo / "artifacts" / "sub16"
hist = pl.read_parquet(sub / "hist.parquet")
msg_all = pl.read_parquet(sub / "messages.parquet")
groups = hist.partition_by(["m", "r"], include_key=True)

def get_truth(days, dev_mod):
    t = -days * DAY
    blocked_map = {
        u: set(items)
        for u, items in msg_all.filter(C("first_t") < t).group_by("u").agg(C("i")).iter_rows()
    }
    labels = {}
    for df_g in groups:
        h_seg = df_g.drop(["m", "r"])
        past, cat, q, future = fold(h_seg, t, dev_mod)
        if not q.height:
            continue
        targets = {u: set(items) for u, items in future.group_by("u").agg(C("i")).iter_rows()}
        pool = set(cat["i"])
        for row in q.iter_rows(named=True):
            u, a = row["u"], row["a"]
            banned = (blocked_map.get(u, set()) & pool) | {a}
            truth = (targets.get(u, set()) & pool) - banned
            if truth:
                labels[(u, a)] = truth
    return labels

print("Building exact truth dicts for dev3...", flush=True)
labels_d3 = get_truth(3, 8)
print("dev3 true pos queries:", len(labels_d3), flush=True)

tr = pl.read_parquet(sub / "feats_d5_m2.parquet")
dv = pl.read_parquet(sub / "feats_d3_m8.parquet")

ORIG_10 = "rate same_loc views favs age personal co msg multi trend".split()
RICH_25 = [
    "rate", "same_loc", "views", "favs", "age", "personal", "co", "msg", "multi", "trend",
    "intent_val", "b4_rank", "pm_rank", "mix_rank", "nearby_rank", "vf_rank",
    "pm_score", "mix_score", "pop_score",
    "hist_len", "user_has_fav", "pool_size", "anchor_co_deg", "anchor_rate", "t_age_since_fav"
]

# Group query ids for CatBoostRanker (sorted by group_id required by CatBoostRanker)
tr = tr.with_columns((pl.col("u").cast(pl.Int64) * 10_000_000_000 + pl.col("a").cast(pl.Int64)).alias("qid")).sort(["qid", "i"])
dv = dv.with_columns((pl.col("u").cast(pl.Int64) * 10_000_000_000 + pl.col("a").cast(pl.Int64)).alias("qid")).sort(["qid", "i"])

# Keep only train queries that have >= 1 positive in mix[:100] for PairLogit/YetiRank (all rows in tr are pos queries, filter qids with >=1 hit)
tr_pos_qids = tr.group_by("qid").agg(pl.col("label").sum().alias("s")).filter(pl.col("s") > 0).select("qid")
tr_rank = tr.join(tr_pos_qids, on="qid", how="semi").sort(["qid", "i"])
print(f"Train rows: all={tr.height}, with>=1 hit in top100={tr_rank.height} ({tr_pos_qids.height} queries)", flush=True)

def eval_scores(df_eval, pred_col, labels_map):
    ndcg = hr10 = r10 = r100 = 0.0
    n_pos = len(labels_map)
    grouped = (
        df_eval.sort(["u", "a", pred_col, "i"], descending=[False, False, True, False])
        .group_by("u", "a")
        .agg(pl.col("i"))
    )
    for u, a, items in grouped.iter_rows():
        y = labels_map[(u, a)]
        sc = score(items, y)
        ndcg += sc[0]
        hr10 += sc[2]
        r10 += sc[4]
        r100 += sc[7]
    return dict(ndcg10=ndcg / n_pos, hr10=hr10 / n_pos, r10=r10 / n_pos, r100=r100 / n_pos)

results = {}

# 1. Baseline reference rankings inside mix[:100] (plus exact b4_rank, pm_rank)
for name, col in [("ref_pm_rank", "pm_rank"), ("ref_b4_rank", "b4_rank"), ("ref_mix_rank", "mix_rank")]:
    dv_tmp = dv.with_columns((-pl.col(col)).cast(pl.Float64).alias("s"))
    results[name] = eval_scores(dv_tmp, "s", labels_d3)

# 2. CatBoostClassifier orig 10
m1 = CatBoostClassifier(iterations=250, depth=6, learning_rate=0.06, l2_leaf_reg=5, thread_count=4, random_seed=42, allow_writing_files=False, verbose=0)
m1.fit(tr.select(ORIG_10).to_numpy(), tr["label"].to_numpy())
p_orig = m1.predict_proba(dv.select(ORIG_10).to_numpy(), thread_count=4)[:, 1]
results["CB_orig10"] = eval_scores(dv.with_columns(pl.Series("s", p_orig)), "s", labels_d3)

# 3. CatBoostClassifier rich 25
m2 = CatBoostClassifier(iterations=300, depth=6, learning_rate=0.05, l2_leaf_reg=8, thread_count=4, random_seed=42, allow_writing_files=False, verbose=0)
m2.fit(tr.select(RICH_25).to_numpy(), tr["label"].to_numpy())
p_rich = m2.predict_proba(dv.select(RICH_25).to_numpy(), thread_count=4)[:, 1]
results["CB_rich25"] = eval_scores(dv.with_columns(pl.Series("s", p_rich)), "s", labels_d3)

# 4. CatBoostRanker YetiRank (rich 25)
pool_tr = Pool(tr_rank.select(RICH_25).to_numpy(), tr_rank["label"].to_numpy(), group_id=tr_rank["qid"].to_numpy())
pool_dv = Pool(dv.select(RICH_25).to_numpy(), group_id=dv["qid"].to_numpy())
m3 = CatBoostRanker(iterations=300, depth=6, learning_rate=0.05, l2_leaf_reg=8, loss_function="YetiRank", thread_count=4, random_seed=42, allow_writing_files=False, verbose=0)
m3.fit(pool_tr)
p_yeti = m3.predict(pool_dv, thread_count=4)
results["Ranker_Yeti"] = eval_scores(dv.with_columns(pl.Series("s", p_yeti)), "s", labels_d3)

# 5. CatBoostRanker PairLogitPairwise (rich 25)
m4 = CatBoostRanker(iterations=300, depth=6, learning_rate=0.05, l2_leaf_reg=8, loss_function="PairLogitPairwise", thread_count=4, random_seed=42, allow_writing_files=False, verbose=0)
m4.fit(pool_tr)
p_pair = m4.predict(pool_dv, thread_count=4)
results["Ranker_PairLogit"] = eval_scores(dv.with_columns(pl.Series("s", p_pair)), "s", labels_d3)

# 6. Ensembles (Exp B + D): RRF / score blend of B4 + PM + CB_rich25 + Ranker_Yeti/PairLogit
dv_ens = dv.with_columns([
    pl.Series("p_orig", p_orig),
    pl.Series("p_rich", p_rich),
    pl.Series("p_yeti", p_yeti),
    pl.Series("p_pair", p_pair),
])

def eval_ensemble(df_e, labels_map, w_b4, w_pm, w_cb, w_yeti, w_pair):
    ndcg = hr10 = r10 = r100 = 0.0
    n_pos = len(labels_map)
    for (u, a), sub_df in df_e.group_by(["u", "a"]):
        y = labels_map[(u, a)]
        b4_ids = [r["i"] for r in sub_df.sort(["b4_rank", "i"]).select("i").iter_rows(named=True)]
        pm_ids = [r["i"] for r in sub_df.sort(["pm_rank", "i"]).select("i").iter_rows(named=True)]
        cb_ids = [r["i"] for r in sub_df.sort(["p_rich", "i"], descending=[True, False]).select("i").iter_rows(named=True)]
        ye_ids = [r["i"] for r in sub_df.sort(["p_yeti", "i"], descending=[True, False]).select("i").iter_rows(named=True)]
        pa_ids = [r["i"] for r in sub_df.sort(["p_pair", "i"], descending=[True, False]).select("i").iter_rows(named=True)]
        parts = []
        if w_b4: parts.append((b4_ids, w_b4))
        if w_pm: parts.append((pm_ids, w_pm))
        if w_cb: parts.append((cb_ids, w_cb))
        if w_yeti: parts.append((ye_ids, w_yeti))
        if w_pair: parts.append((pa_ids, w_pair))
        items = fuse(parts, 100)
        sc = score(items, y)
        ndcg += sc[0]; hr10 += sc[2]; r10 += sc[4]; r100 += sc[7]
    return dict(ndcg10=ndcg / n_pos, hr10=hr10 / n_pos, r10=r10 / n_pos, r100=r100 / n_pos)

for label, wb, wp, wc, wy, wpa in [
    ("Ens_B4+CB", 1.5, 0, 1.5, 0, 0),
    ("Ens_PM+CB", 0, 1.5, 1.5, 0, 0),
    ("Ens_B4+PM+CB", 1.0, 1.2, 1.5, 0, 0),
    ("Ens_B4+PM+Yeti", 1.0, 1.2, 0, 1.5, 0),
    ("Ens_PM+Pair", 0, 1.2, 0, 0, 1.5),
    ("Ens_B4+PM+Pair+CB", 0.8, 1.0, 1.0, 0, 1.2),
]:
    results[label] = eval_ensemble(dv_ens, labels_d3, wb, wp, wc, wy, wpa)

print("\n=== EXP D & ENSEMBLES ON SUB16 DEV3 (pos=253) ===", flush=True)
for k, v in sorted(results.items(), key=lambda x: -x[1]["ndcg10"]):
    print(f"  {k:20s} NDCG@10={v['ndcg10']:.5f} HR10={v['hr10']:.5f} R10={v['r10']:.5f} R100={v['r100']:.5f}")

# Feature importances of CB_rich25 & Ranker_PairLogit
print("\n=== TOP 12 IMPORTANCES (CB_rich25) ===")
for f, imp in sorted(zip(RICH_25, m2.get_feature_importance()), key=lambda x: -x[1])[:12]:
    print(f"  {f:18s}: {imp:.2f}")

(sub / "exp_d_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
