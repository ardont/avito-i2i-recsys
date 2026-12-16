import json
import os
import pathlib
import sys
import numpy as np
import polars as pl
from catboost import CatBoostRanker, Pool

sys.stdout.reconfigure(encoding="utf-8")
repo = pathlib.Path(__file__).resolve().parent.parent
os.chdir(repo)
sys.path.insert(0, str(repo))
from src.metrics import score

sub4 = repo / "artifacts" / "sub4"
m_yeti = CatBoostRanker().load_model(str(sub4 / "ranker_yeti.cbm"))
RICH_25 = [
    "rate", "same_loc", "views", "favs", "age", "personal", "co", "msg", "multi", "trend",
    "intent_val", "b4_rank", "pm_rank", "mix_rank", "nearby_rank", "vf_rank",
    "pm_score", "mix_score", "pop_score",
    "hist_len", "user_has_fav", "pool_size", "anchor_co_deg", "anchor_rate", "t_age_since_fav"
]

def eval_cached_fold(fname, true_pos_count, true_req_count):
    df = pl.read_parquet(sub4 / fname)
    dq = df.with_columns((pl.col("u").cast(pl.Int64) * 10_000_000_000 + pl.col("a").cast(pl.Int64)).alias("qid")).sort(["qid", "i"])
    py = m_yeti.predict(Pool(dq.select(RICH_25).to_numpy(), group_id=dq["qid"].to_numpy()), thread_count=2)
    dq = dq.with_columns([
        pl.Series("p_yeti", py),
        pl.Series("p_yeti_tmp", py),
    ]).with_columns([
        pl.col("p_yeti").rank(method="ordinal", descending=True).over(["u", "a"]).alias("_ry"),
    ])
    fill_sc = (
        pl.when(pl.col("multi") <= 100).then(1.4 / (9.0 + pl.col("multi"))).otherwise(0.0)
        + pl.when(pl.col("co") <= 100).then(0.8 / (9.0 + pl.col("co"))).otherwise(0.0)
        + pl.when(pl.col("nearby_rank") <= 100).then(0.65 / (9.0 + pl.col("nearby_rank"))).otherwise(0.0)
        + pl.when(pl.col("trend") <= 100).then(0.45 / (9.0 + pl.col("trend"))).otherwise(0.0)
    )
    is_pers = pl.col("personal") <= 100
    yeti_rr = pl.lit(1.0) / (9.0 + pl.col("_ry"))
    exprs = {
        "ref_B4": -pl.col("b4_rank").cast(pl.Float64),
        "ref_PM": -pl.col("pm_rank").cast(pl.Float64),
        "strict_base": pl.when(is_pers).then(1000.0 - pl.col("personal")).otherwise(fill_sc),
        "D_yeti+fill": pl.when(is_pers).then(1000.0 - pl.col("personal")).otherwise(0.5 * fill_sc + 1.0 * yeti_rr),
    }
    # Truth map from label==1 inside mix[:100]; note queries with 0 hits inside mix[:100] contribute 0 to all methods
    truth_map = {}
    for (u, a), grp in dq.filter(pl.col("label") == 1).group_by(["u", "a"]):
        truth_map[(u, a)] = set(grp["i"].to_list())
    # All unique (u,a) in cached df
    all_q = dq.select("u", "a").unique().iter_rows()
    for u, a in all_q:
        truth_map.setdefault((u, a), set())

    per_q = {}
    metrics = {}
    for name, expr in exprs.items():
        nd = hr = r10 = 0.0
        q_sc = {}
        for u, a, items in dq.with_columns(expr.alias("_s")).sort(["u","a","_s","i"], descending=[False,False,True,False]).group_by("u","a").agg(pl.col("i")).iter_rows():
            y = truth_map[(u, a)]
            if not y:
                q_sc[(u, a)] = 0.0
                continue
            # Note: since truth_map only has hits in mix[:100], normalize carefully:
            sc = score(items, y)
            nd += sc[0]; hr += sc[2]; r10 += sc[4]
            q_sc[(u, a)] = sc[0]
        per_q[name] = q_sc
        metrics[name] = dict(ndcg10_in_mix=nd/true_pos_count, hr10=hr/true_pos_count, ndcg10_all=nd/true_req_count)

    # Paired bootstrap on cached queries
    def boot(sa, sb, n_boot=2000, seed=42):
        by_u = {}
        for (u, a), va in sa.items():
            vb = sb[(u, a)]
            if u not in by_u: by_u[u] = [0.0, 0]
            by_u[u][0] += (va - vb); by_u[u][1] += 1
        arr = np.array(list(by_u.values()), dtype=np.float64)
        rng = np.random.default_rng(seed)
        ds = np.empty(n_boot)
        for b in range(n_boot):
            idx = rng.integers(0, len(arr), size=len(arr))
            s = arr[idx].sum(axis=0)
            ds[b] = s[0] / true_pos_count
        return {
            "n_users": len(arr),
            "n_queries": int(arr[:,1].sum()),
            "delta_ndcg10": float(arr[:,0].sum() / true_pos_count),
            "ci95": [float(np.percentile(ds, 2.5)), float(np.percentile(ds, 97.5))],
            "p_pos": float((ds > 0).mean()),
        }

    return metrics, {
        "strict_vs_B4": boot(per_q["strict_base"], per_q["ref_B4"]),
        "strict_vs_PM": boot(per_q["strict_base"], per_q["ref_PM"]),
        "Dyeti_vs_B4": boot(per_q["D_yeti+fill"], per_q["ref_B4"]),
        "Dyeti_vs_strict": boot(per_q["D_yeti+fill"], per_q["strict_base"]),
    }

v2_meta = json.loads((sub4 / "val2_results.json").read_text(encoding="utf-8"))
m2, b2 = eval_cached_fold("feats_d2_m8.parquet", v2_meta["stats_val2"]["pos"], v2_meta["stats_val2"]["reqs"])
print("=== VAL2 (-2d) D_yeti+fill & PAIRED BOOTSTRAP (approx in-mix truth) ===")
print("metrics:", m2)
print("boot:", b2)

m5, b5 = eval_cached_fold("feats_d5_m2.parquet", 3880, 96445)
print("=== TRAIN5 (-5d) PAIRED BOOTSTRAP ===")
print("metrics:", m5)
print("boot:", b5)

(sub4 / "boot_d2_d5.json").write_text(json.dumps({"val2_metrics": m2, "val2_boot": b2, "train5_metrics": m5, "train5_boot": b5}, indent=2), encoding="utf-8")
