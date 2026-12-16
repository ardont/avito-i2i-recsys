import json
import os
import pathlib
import sys
import time
import numpy as np
import polars as pl
from catboost import CatBoostClassifier, CatBoostRanker, Pool

sys.stdout.reconfigure(encoding="utf-8")
repo = pathlib.Path(__file__).resolve().parent.parent
os.chdir(repo)
sys.path.insert(0, str(repo))

from src.retrieval import fuse
from src.metrics import score

sub4 = repo / "artifacts" / "sub4"
tr = pl.read_parquet(sub4 / "feats_d5_m2.parquet")
dv = pl.read_parquet(sub4 / "feats_d3_m8.parquet")
raw_labels = json.loads((sub4 / "labels_d3_m8.json").read_text(encoding="utf-8"))
labels_d3 = {tuple(map(int, k.split("_"))): set(v) for k, v in raw_labels.items()}
print(f"sub4 tr={tr.height}, dv={dv.height}, pos_queries={len(labels_d3)}", flush=True)

ORIG_10 = "rate same_loc views favs age personal co msg multi trend".split()
RICH_25 = [
    "rate", "same_loc", "views", "favs", "age", "personal", "co", "msg", "multi", "trend",
    "intent_val", "b4_rank", "pm_rank", "mix_rank", "nearby_rank", "vf_rank",
    "pm_score", "mix_score", "pop_score",
    "hist_len", "user_has_fav", "pool_size", "anchor_co_deg", "anchor_rate", "t_age_since_fav"
]

tr = tr.with_columns((pl.col("u").cast(pl.Int64) * 10_000_000_000 + pl.col("a").cast(pl.Int64)).alias("qid")).sort(["qid", "i"])
dv = dv.with_columns((pl.col("u").cast(pl.Int64) * 10_000_000_000 + pl.col("a").cast(pl.Int64)).alias("qid")).sort(["qid", "i"])

tr_pos_qids = tr.group_by("qid").agg(pl.col("label").sum().alias("s")).filter(pl.col("s") > 0).select("qid")
tr_rank = tr.join(tr_pos_qids, on="qid", how="semi").sort(["qid", "i"])
print(f"tr_rank rows={tr_rank.height} ({tr_pos_qids.height} queries)", flush=True)

def eval_scores(df_eval, pred_col):
    ndcg = hr10 = r10 = r100 = 0.0
    n_pos = len(labels_d3)
    grouped = (
        df_eval.sort(["u", "a", pred_col, "i"], descending=[False, False, True, False])
        .group_by("u", "a")
        .agg(pl.col("i"))
    )
    for u, a, items in grouped.iter_rows():
        y = labels_d3[(u, a)]
        sc = score(items, y)
        ndcg += sc[0]; hr10 += sc[2]; r10 += sc[4]; r100 += sc[7]
    return dict(ndcg10=ndcg / n_pos, hr10=hr10 / n_pos, r10=r10 / n_pos, r100=r100 / n_pos)

res = {}

t0 = time.monotonic()
m_orig = CatBoostClassifier(iterations=200, depth=6, learning_rate=0.08, l2_leaf_reg=5, thread_count=4, random_seed=42, allow_writing_files=False, verbose=0)
m_orig.fit(tr.select(ORIG_10).to_numpy(), tr["label"].to_numpy())
p_orig = m_orig.predict_proba(dv.select(ORIG_10).to_numpy(), thread_count=4)[:, 1]
res["CB_orig10"] = eval_scores(dv.with_columns(pl.Series("s", p_orig)), "s")
print("CB_orig10:", res["CB_orig10"]["ndcg10"], f"({time.monotonic()-t0:.1f}s)", flush=True)

t0 = time.monotonic()
pool_tr = Pool(tr_rank.select(RICH_25).to_numpy(), tr_rank["label"].to_numpy(), group_id=tr_rank["qid"].to_numpy())
pool_dv = Pool(dv.select(RICH_25).to_numpy(), group_id=dv["qid"].to_numpy())

m_yeti = CatBoostRanker(iterations=250, depth=6, learning_rate=0.06, l2_leaf_reg=8, loss_function="YetiRank", thread_count=4, random_seed=42, allow_writing_files=False, verbose=0)
m_yeti.fit(pool_tr)
p_yeti = m_yeti.predict(pool_dv, thread_count=4)
res["Ranker_Yeti"] = eval_scores(dv.with_columns(pl.Series("s", p_yeti)), "s")
print("Ranker_Yeti:", res["Ranker_Yeti"]["ndcg10"], f"({time.monotonic()-t0:.1f}s)", flush=True)

t0 = time.monotonic()
m_pair = CatBoostRanker(iterations=250, depth=6, learning_rate=0.06, l2_leaf_reg=8, loss_function="PairLogitPairwise:max_pairs=20", thread_count=4, random_seed=42, allow_writing_files=False, verbose=0)
m_pair.fit(pool_tr)
p_pair = m_pair.predict(pool_dv, thread_count=4)
res["Ranker_PairLogit"] = eval_scores(dv.with_columns(pl.Series("s", p_pair)), "s")
print("Ranker_PairLogit:", res["Ranker_PairLogit"]["ndcg10"], f"({time.monotonic()-t0:.1f}s)", flush=True)

# Also train PairLogit on ALL 100-item queries (or max_pairs=15, depth=5) & CB_rich25
t0 = time.monotonic()
m_cb25 = CatBoostClassifier(iterations=250, depth=6, learning_rate=0.06, l2_leaf_reg=8, thread_count=4, random_seed=42, allow_writing_files=False, verbose=0)
m_cb25.fit(tr.select(RICH_25).to_numpy(), tr["label"].to_numpy())
p_cb25 = m_cb25.predict_proba(dv.select(RICH_25).to_numpy(), thread_count=4)[:, 1]
res["CB_rich25"] = eval_scores(dv.with_columns(pl.Series("s", p_cb25)), "s")
print("CB_rich25:", res["CB_rich25"]["ndcg10"], f"({time.monotonic()-t0:.1f}s)", flush=True)

# Fast vectorised ensembles via rank & score blending
dv_e = dv.with_columns([
    pl.Series("p_orig", p_orig),
    pl.Series("p_yeti", p_yeti),
    pl.Series("p_pair", p_pair),
    pl.Series("p_cb25", p_cb25),
    # Strict personal + fav lock score proxy inside mix[:100]
    (pl.when(pl.col("favs") > 0).then(1000.0).when(pl.col("views") >= 2).then(500.0).otherwise(0.0) + pl.col("intent_val")).alias("fav_lock_key"),
])

# Evaluate RRF/rank fusion ensembles cleanly
def eval_ens_dict(name, score_expr_parts):
    ndcg = hr10 = r10 = r100 = 0.0
    n_pos = len(labels_d3)
    # Build per-query rank for each predictor in Polars
    rank_exprs = []
    for idx, (col, desc) in enumerate(score_expr_parts.keys()):
        rank_exprs.append(pl.col(col).rank(method="ordinal", descending=desc).over(["u", "a"]).alias(f"_r{idx}"))
    tmp = dv_e.with_columns(rank_exprs)
    total_expr = pl.lit(0.0)
    for idx, ((col, desc), w) in enumerate(score_expr_parts.items()):
        total_expr = total_expr + pl.lit(float(w)) / (9.0 + pl.col(f"_r{idx}"))  # rank 1 -> 10
    grouped = (
        tmp.with_columns(total_expr.alias("_ens"))
        .sort(["u", "a", "_ens", "i"], descending=[False, False, True, False])
        .group_by("u", "a")
        .agg(pl.col("i"))
    )
    for u, a, items in grouped.iter_rows():
        y = labels_d3[(u, a)]
        sc = score(items, y)
        ndcg += sc[0]; hr10 += sc[2]; r10 += sc[4]; r100 += sc[7]
    res[name] = dict(ndcg10=ndcg / n_pos, hr10=hr10 / n_pos, r10=r10 / n_pos, r100=r100 / n_pos)

# Add base references too
eval_ens_dict("ref_B4_in_mix", {("b4_rank", False): 1.0})
eval_ens_dict("ref_PM_in_mix", {("pm_rank", False): 1.0})
eval_ens_dict("Ens_B4+Pair", {("b4_rank", False): 1.2, ("p_pair", True): 1.5})
eval_ens_dict("Ens_PM+Pair", {("pm_rank", False): 1.2, ("p_pair", True): 1.5})
eval_ens_dict("Ens_PM+Pair_2_1", {("pm_rank", False): 2.0, ("p_pair", True): 1.0})
eval_ens_dict("Ens_B4+PM+Pair", {("b4_rank", False): 1.0, ("pm_rank", False): 1.0, ("p_pair", True): 1.5})
eval_ens_dict("Ens_B4+PM+Yeti", {("b4_rank", False): 1.0, ("pm_rank", False): 1.0, ("p_yeti", True): 1.5})
eval_ens_dict("Ens_PM+CBorig", {("pm_rank", False): 1.5, ("p_orig", True): 1.0})
eval_ens_dict("Ens_B4+PM+CBorig", {("b4_rank", False): 1.0, ("pm_rank", False): 1.0, ("p_orig", True): 1.0})
eval_ens_dict("Ens_PM+Pair+CBorig", {("pm_rank", False): 1.2, ("p_pair", True): 1.2, ("p_orig", True): 0.8})

# Normalized score blending (z-score per query of p_pair + pm_score + intent)
tmp_z = dv_e.with_columns([
    ((pl.col("p_pair") - pl.col("p_pair").mean().over(["u", "a"])) / (pl.col("p_pair").std().over(["u", "a"]) + 1e-6)).alias("z_pair"),
    ((pl.col("pm_score") - pl.col("pm_score").mean().over(["u", "a"])) / (pl.col("pm_score").std().over(["u", "a"]) + 1e-6)).alias("z_pm"),
    (pl.when(pl.col("personal") <= 100).then(1.0 / (9.0 + pl.col("personal"))).otherwise(0.0)).alias("pers_rr"),
])
for w_pair, w_pm, w_pers in [(1.0, 1.0, 0.0), (1.0, 1.5, 0.0), (1.0, 1.0, 3.0), (1.0, 1.2, 4.0)]:
    sc_df = tmp_z.with_columns((pl.lit(w_pair)*pl.col("z_pair") + pl.lit(w_pm)*pl.col("z_pm") + pl.lit(w_pers)*pl.col("pers_rr")).alias("z_ens"))
    res[f"Z_{w_pair}_{w_pm}_{w_pers}"] = eval_scores(sc_df, "z_ens")

print("\n=== SUB4 DEV3 EXP D + ENSEMBLES (pos=1213) ===", flush=True)
for k, v in sorted(res.items(), key=lambda x: -x[1]["ndcg10"]):
    print(f"  {k:22s} NDCG@10={v['ndcg10']:.5f} HR10={v['hr10']:.5f} R10={v['r10']:.5f} R100={v['r100']:.5f}")

print("\n=== TOP 12 IMPORTANCES (Ranker_PairLogit) ===")
for f, imp in sorted(zip(RICH_25, m_pair.get_feature_importance(pool_tr)), key=lambda x: -x[1])[:12]:
    print(f"  {f:18s}: {imp:.2f}")

# Save models & results
m_pair.save_model(str(sub4 / "ranker_pair.cbm"))
m_orig.save_model(str(sub4 / "cb_orig10.cbm"))
(sub4 / "exp_d_sub4.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
