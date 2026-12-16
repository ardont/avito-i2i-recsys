import json
import os
import pathlib
import shutil
import subprocess
import sys
import numpy as np
import polars as pl
from catboost import CatBoostRanker, Pool

sys.stdout.reconfigure(encoding="utf-8")
repo = pathlib.Path(__file__).resolve().parent.parent
desktop = pathlib.Path(os.path.expandvars(r"%USERPROFILE%\Desktop"))
os.chdir(repo)
sys.path.insert(0, str(repo))

from src.metrics import score

# 1. Ensure AVITO_ATTEMPTS/02 has config & git commit
att2 = desktop / "AVITO_ATTEMPTS" / "02"
shutil.copyfile(repo / "configs/run_lowmem.json", att2 / "run_lowmem.json")
commit_full = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
commit_short = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
(att2 / "GIT_COMMIT.txt").write_text(f"{commit_short}\n{commit_full}\n", encoding="utf-8")
print("Updated AVITO_ATTEMPTS/02 with run_lowmem.json & GIT_COMMIT.txt", flush=True)

# 2. Load sub4 dev3 (-3d) & val2 (-2d) cached feature tables
sub4 = repo / "artifacts" / "sub4"
dv3 = pl.read_parquet(sub4 / "feats_d3_m8.parquet")
v2 = pl.read_parquet(sub4 / "feats_d2_m8.parquet")
labels_d3 = {tuple(map(int, k.split("_"))): set(v) for k, v in json.loads((sub4 / "labels_d3_m8.json").read_text(encoding="utf-8")).items()}

# Reconstruct val2 labels map from sub4 labels or ground truth inside mix[:100]?
# Wait: for val2, feats_d2_m8 only holds labels inside mix[:100], whereas exact val2_results.json has total pos=854!
# Load stats_val2 from val2_results.json and check how many val2 pos queries have >=1 hit in mix[:100] vs total 854.
v2_meta = json.loads((sub4 / "val2_results.json").read_text(encoding="utf-8"))
v2_pos_total = v2_meta["stats_val2"]["pos"]
v2_reqs_total = v2_meta["stats_val2"]["reqs"]

m_yeti = CatBoostRanker().load_model(str(sub4 / "ranker_yeti.cbm"))
RICH_25 = [
    "rate", "same_loc", "views", "favs", "age", "personal", "co", "msg", "multi", "trend",
    "intent_val", "b4_rank", "pm_rank", "mix_rank", "nearby_rank", "vf_rank",
    "pm_score", "mix_score", "pop_score",
    "hist_len", "user_has_fav", "pool_size", "anchor_co_deg", "anchor_rate", "t_age_since_fav"
]

def add_yeti(df):
    dq = df.with_columns((pl.col("u").cast(pl.Int64) * 10_000_000_000 + pl.col("a").cast(pl.Int64)).alias("qid")).sort(["qid", "i"])
    py = m_yeti.predict(Pool(dq.select(RICH_25).to_numpy(), group_id=dq["qid"].to_numpy()), thread_count=2)
    return dq.with_columns(pl.Series("p_yeti", py))

dv3 = add_yeti(dv3)

# Helper: build candidate rankings for Hypotheses A-E on dev3 (full denominators from labels_d3!)
# Reconstruct fill_pool score from ranks (ms:1.4, co:0.8, nearby:0.65, trend:0.45): rank 1 -> 1/(9+rank)
def build_exprs(df):
    fill_sc = (
        pl.when(pl.col("multi") <= 100).then(1.4 / (9.0 + pl.col("multi"))).otherwise(0.0)
        + pl.when(pl.col("co") <= 100).then(0.8 / (9.0 + pl.col("co"))).otherwise(0.0)
        + pl.when(pl.col("nearby_rank") <= 100).then(0.65 / (9.0 + pl.col("nearby_rank"))).otherwise(0.0)
        + pl.when(pl.col("trend") <= 100).then(0.45 / (9.0 + pl.col("trend"))).otherwise(0.0)
    )
    b4_fill_sc = (
        pl.when(pl.col("trend") <= 100).then(1.0 / (9.0 + pl.col("trend"))).otherwise(0.0)
    )
    is_pers = pl.col("personal") <= 100
    # Strictly ordered personal score > 100, fill in [0, 10)
    strict_base = pl.when(is_pers).then(1000.0 - pl.col("personal")).otherwise(fill_sc)
    # Hyp A: intent threshold tau -> lock personal items ONLY if intent_val >= tau, else let fill compete via pm_score
    hyp_a_03 = pl.when(is_pers & (pl.col("intent_val") >= 0.3)).then(1000.0 - pl.col("personal")).otherwise(pl.col("pm_score"))
    hyp_a_05 = pl.when(is_pers & (pl.col("intent_val") >= 0.5)).then(1000.0 - pl.col("personal")).otherwise(pl.col("pm_score"))
    hyp_a_08 = pl.when(is_pers & (pl.col("intent_val") >= 0.8)).then(1000.0 - pl.col("personal")).otherwise(pl.col("pm_score"))
    hyp_a_12 = pl.when(is_pers & (pl.col("intent_val") >= 1.2)).then(1000.0 - pl.col("personal")).otherwise(pl.col("pm_score"))
    # Hyp B: lock at most K personal items strictly in Top-10, rest filled by pm_score / fill_sc
    hyp_b_k3 = pl.when(pl.col("personal") <= 3).then(1000.0 - pl.col("personal")).otherwise(pl.col("pm_score"))
    hyp_b_k5 = pl.when(pl.col("personal") <= 5).then(1000.0 - pl.col("personal")).otherwise(pl.col("pm_score"))
    hyp_b_k7 = pl.when(pl.col("personal") <= 7).then(1000.0 - pl.col("personal")).otherwise(pl.col("pm_score"))
    # Hyp C: strict_fill with higher trend weight (+B4 trend boost in fill)
    fill_b4_blend = fill_sc + 0.55 * b4_fill_sc
    hyp_c_b4fill = pl.when(is_pers).then(1000.0 - pl.col("personal")).otherwise(fill_b4_blend)
    # Hyp D: strict_fill with YetiRank ONLY for ranking non-personal candidates!
    # Normalize p_yeti per query via rank -> 1/(9 + r_yeti) in [0, 0.1]
    df2 = df.with_columns([
        pl.col("p_yeti").rank(method="ordinal", descending=True).over(["u", "a"]).alias("_ry"),
    ])
    yeti_nonpers = pl.lit(1.0) / (9.0 + pl.col("_ry"))
    hyp_d_yeti_tail = pl.when(is_pers).then(1000.0 - pl.col("personal")).otherwise(yeti_nonpers)
    hyp_d_yeti_fill = pl.when(is_pers).then(1000.0 - pl.col("personal")).otherwise(0.5 * fill_sc + 1.0 * yeti_nonpers)
    # Hyp E: separate strategy for queries WITHOUT strong personal signals (user_has_fav==0 or hist_len<=2 -> pm_score/yeti, else strict_base)
    strong_u = (pl.col("user_has_fav") > 0) | (pl.col("hist_len") >= 5)
    hyp_e_pm = pl.when(strong_u).then(strict_base).otherwise(pl.col("pm_score"))
    hyp_e_yeti = pl.when(strong_u).then(strict_base).otherwise(yeti_nonpers)
    # Also ref B4 and personal_multi
    ref_b4 = -pl.col("b4_rank").cast(pl.Float64)
    ref_pm = -pl.col("pm_rank").cast(pl.Float64)
    return df2, {
        "ref_B4": ref_b4, "ref_PM": ref_pm, "strict_base": strict_base,
        "A_tau_0.3": hyp_a_03, "A_tau_0.5": hyp_a_05, "A_tau_0.8": hyp_a_08, "A_tau_1.2": hyp_a_12,
        "B_lock_K3": hyp_b_k3, "B_lock_K5": hyp_b_k5, "B_lock_K7": hyp_b_k7,
        "C_b4_fill": hyp_c_b4fill,
        "D_yeti_tail": hyp_d_yeti_tail, "D_yeti+fill": hyp_d_yeti_fill,
        "E_weak_PM": hyp_e_pm, "E_weak_Yeti": hyp_e_yeti,
    }

df_d3, exprs_d3 = build_exprs(dv3)
per_q_d3 = {}
res_d3 = {}
n_pos3 = len(labels_d3)
for name, expr in exprs_d3.items():
    nd = hr = r10 = r100 = 0.0
    q_scores = {}
    for u, a, items in df_d3.with_columns(expr.alias("_s")).sort(["u","a","_s","i"], descending=[False,False,True,False]).group_by("u","a").agg(pl.col("i")).iter_rows():
        sc = score(items, labels_d3[(u, a)])
        nd += sc[0]; hr += sc[2]; r10 += sc[4]; r100 += sc[7]
        q_scores[(u, a)] = (sc[0], sc[7])
    per_q_d3[name] = q_scores
    res_d3[name] = dict(ndcg10=nd/n_pos3, hr10=hr/n_pos3, r10=r10/n_pos3, r100=r100/n_pos3)

print("\n=== DEV3 (sub4, pos=1213) HYPOTHESES A-E ===", flush=True)
for k, v in sorted(res_d3.items(), key=lambda x: -x[1]["ndcg10"]):
    print(f"  {k:15s} NDCG@10={v['ndcg10']:.5f} (dB4={v['ndcg10']-res_d3['ref_B4']['ndcg10']:+.5f}, dStrict={v['ndcg10']-res_d3['strict_base']['ndcg10']:+.5f}) HR10={v['hr10']:.5f} R10={v['r10']:.5f} R100={v['r100']:.5f}")

# Paired bootstrap by user_id (2000 resamples) on dev3
def paired_bootstrap_by_user(scores_a, scores_b, n_boot=2000, seed=42):
    # Aggregate sum of delta and count of pos queries per user_id
    by_u = {}
    for (u, a), (nd_a, r100_a) in scores_a.items():
        nd_b, r100_b = scores_b[(u, a)]
        if u not in by_u:
            by_u[u] = [0.0, 0.0, 0]
        by_u[u][0] += (nd_a - nd_b)
        by_u[u][1] += (r100_a - r100_b)
        by_u[u][2] += 1
    arr = np.array(list(by_u.values()), dtype=np.float64)  # N_users x 3
    rng = np.random.default_rng(seed)
    n_u = len(arr)
    d_ndcg = np.empty(n_boot)
    d_r100 = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n_u, size=n_u)
        samp = arr[idx].sum(axis=0)
        d_ndcg[b] = samp[0] / samp[2]
        d_r100[b] = samp[1] / samp[2]
    obs_nd = arr[:, 0].sum() / arr[:, 2].sum()
    obs_r = arr[:, 1].sum() / arr[:, 2].sum()
    return {
        "n_users": n_u,
        "n_queries": int(arr[:, 2].sum()),
        "delta_ndcg10": float(obs_nd),
        "ci95_ndcg10": [float(np.percentile(d_ndcg, 2.5)), float(np.percentile(d_ndcg, 97.5))],
        "p_positive_ndcg10": float((d_ndcg > 0).mean()),
        "delta_recall100": float(obs_r),
        "ci95_recall100": [float(np.percentile(d_r100, 2.5)), float(np.percentile(d_r100, 97.5))],
        "p_positive_recall100": float((d_r100 > 0).mean()),
    }

boot_d3_vs_b4 = paired_bootstrap_by_user(per_q_d3["strict_base"], per_q_d3["ref_B4"])
boot_d3_vs_pm = paired_bootstrap_by_user(per_q_d3["strict_base"], per_q_d3["ref_PM"])
boot_yeti_tail_vs_b4 = paired_bootstrap_by_user(per_q_d3["D_yeti_tail"], per_q_d3["ref_B4"])
print("\n=== PAIRED BOOTSTRAP ON DEV3 (2000 user resamples) ===")
print("strict_base vs ref_B4:", boot_d3_vs_b4)
print("strict_base vs ref_PM:", boot_d3_vs_pm)
print("D_yeti_tail vs ref_B4:", boot_yeti_tail_vs_b4)

(sub4 / "exp_ae_dev3_bootstrap.json").write_text(json.dumps({
    "dev3_results": res_d3,
    "bootstrap_dev3": {
        "strict_vs_B4": boot_d3_vs_b4,
        "strict_vs_PM": boot_d3_vs_pm,
        "D_yeti_tail_vs_B4": boot_yeti_tail_vs_b4,
    }
}, indent=2), encoding="utf-8")
