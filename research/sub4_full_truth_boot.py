"""Stage 4 Verification (P1 + P5) per exact (m, r) segment:
1. Full-truth 2,000-resample user-level paired bootstrap on dev3, val2, hold1 over sub4.
2. Exact measurement of P1 seed discrepancy per (m, r) segment:
   - valid_raw20: legacy rows[:20] before filtering
   - infer_raw5:  legacy rows[:5] before filtering (used when valid=False)
   - unified_f4:  Stage 4 fix (filtered history[:4] identical in valid & inference)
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

from src.validation import DAY, fold, C
from src.retrieval import graph, popularity, personal, multi, fuse, intent
from src.inference import admissible
from src.metrics import score

sub4 = REPO / "artifacts" / "sub4"
msg_all = pl.read_parquet(sub4 / "messages.parquet")
bucket_dirs = sorted((sub4 / "hist").glob("b=*"))


def eval_seed_modes(days: int, seed_mode: str):
    t = -days * DAY
    blocked_map = {}
    for row in msg_all.filter(C("first_t") < t).group_by("u").agg(C("i")).iter_rows():
        blocked_map[row[0]] = set(row[1])

    per_user = defaultdict(lambda: {"strict": [], "b4": [], "pm": []})
    preds = {}
    totals = defaultdict(float)

    for bdir in bucket_dirs:
        hb = pl.scan_parquet(str(bdir / "*.parquet"), hive_partitioning=False).collect(engine="streaming")
        for h in hb.partition_by(["m", "r"], include_key=False):
            past, cat, q, fut = fold(h, t, 8)
            if q.is_empty():
                continue
            tmap = {}
            if not fut.is_empty():
                for row in fut.group_by("u").agg(C("i")).iter_rows():
                    tmap[row[0]] = set(row[1])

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
            if seed_mode == "valid_raw20":
                for rows in p.values():
                    seeds.update(x["i"] for x in rows[:20])
            elif seed_mode == "infer_raw5":
                for rows in p.values():
                    seeds.update(x["i"] for x in rows[:5])
            elif seed_mode == "unified_f4":
                for row in q.iter_rows(named=True):
                    u, a = row["u"], row["a"]
                    banned = (blocked_map.get(u, set()) & pool) | {a}
                    hist_items = [x["i"] for x in p[u] if x["i"] in pool and x["i"] not in banned]
                    seeds.update(hist_items[:4])
            else:
                raise ValueError(seed_mode)

            graphs = graph(past, seeds, t, ranks, days=14)

            for row in q.iter_rows(named=True):
                u, a = row["u"], row["a"]
                banned = (blocked_map.get(u, set()) & pool) | {a}
                history = [x for x in p[u] if x["i"] in pool and x["i"] not in banned]
                recent_items = [x["i"] for x in history]
                top = [x["i"] for x in sorted(history, key=lambda x: -intent(x, t))]
                trend = admissible(pop, banned, 500)
                nearby = admissible(local[loc[a]], banned, 100)
                base = list(dict.fromkeys(chain(top, trend)))[:500]
                co, _, _ = [admissible(g.get(a, []), banned) for g in graphs]
                ms = admissible(multi([a] + recent_items[:4], graphs), banned)
                fill_pool = fuse([(ms, 1.4), (co, 0.8), (nearby, 0.65), (trend, 0.45)])
                sf = list(dict.fromkeys(chain(top, fill_pool)))[:500]
                pm = fuse([(top[:100], 4), (trend, 0.45), (nearby, 0.65), (ms, 1.4)])

                preds[(u, a)] = tuple(sf[:10])
                truth = (tmap.get(u, set()) & pool) - banned
                totals["requests"] += 1
                if truth:
                    totals["pos"] += 1
                    s_sf = score(sf, truth)
                    s_b4 = score(base, truth)
                    s_pm = score(pm, truth)
                    # score indices: 0=ndcg10, 1=oracle, 2=hr10, 4=r10, 7=r100
                    for k, idx in [("ndcg10", 0), ("hr10", 2), ("r10", 4), ("r100", 7)]:
                        totals[f"sf_{k}"] += s_sf[idx]
                        totals[f"b4_{k}"] += s_b4[idx]
                        totals[f"pm_{k}"] += s_pm[idx]
                    per_user[u]["strict"].append(s_sf[0])
                    per_user[u]["b4"].append(s_b4[0])
                    per_user[u]["pm"].append(s_pm[0])
        del hb
        gc.collect()

    n_pos = int(totals["pos"])
    summary = {
        "requests": int(totals["requests"]),
        "pos": n_pos,
        "users_pos": len(per_user),
        "strict_fill": {k: round(totals[f"sf_{k}"] / n_pos, 5) for k in ["ndcg10", "hr10", "r10", "r100"]},
        "B4": {k: round(totals[f"b4_{k}"] / n_pos, 5) for k in ["ndcg10", "hr10", "r10", "r100"]},
        "personal_multi": {k: round(totals[f"pm_{k}"] / n_pos, 5) for k in ["ndcg10", "hr10", "r10", "r100"]},
    }
    return summary, per_user, preds


def user_bootstrap(per_user, a_key, b_key, n_boot=2000, seed=42):
    rng = np.random.default_rng(seed)
    users = sorted(per_user.keys())
    sum_a = np.array([sum(per_user[u][a_key]) for u in users])
    sum_b = np.array([sum(per_user[u][b_key]) for u in users])
    cnt = np.array([len(per_user[u][a_key]) for u in users])
    m = len(users)
    idx = rng.integers(0, m, size=(n_boot, m))
    mean_a = sum_a[idx].sum(axis=1) / cnt[idx].sum(axis=1)
    mean_b = sum_b[idx].sum(axis=1) / cnt[idx].sum(axis=1)
    diff = mean_a - mean_b
    return {
        "delta_point": round(float(sum_a.sum() / cnt.sum() - sum_b.sum() / cnt.sum()), 5),
        "ci95": [round(float(np.percentile(diff, 2.5)), 5), round(float(np.percentile(diff, 97.5)), 5)],
        "share_gt_0": round(float((diff > 0).mean()), 4),
    }


def main():
    out = {}
    for name, days in [("dev3", 3), ("val2", 2), ("hold1", 1)]:
        t0 = time.monotonic()
        s_raw5, _, p_raw5 = eval_seed_modes(days, "infer_raw5")
        s_f4, u_f4, p_f4 = eval_seed_modes(days, "unified_f4")
        extra = {}
        if name == "val2":
            _, _, p_raw20 = eval_seed_modes(days, "valid_raw20")
            extra["pred_diff_valid_raw20_vs_f4"] = sum(1 for k in p_f4 if p_f4[k] != p_raw20[k])
        changed = sum(1 for k in p_f4 if p_f4[k] != p_raw5[k])
        top1_changed = sum(1 for k in p_f4 if p_f4[k][:1] != p_raw5[k][:1])
        out[name] = {
            "seconds": round(time.monotonic() - t0, 1),
            "infer_raw5": s_raw5,
            "unified_f4": s_f4,
            "pred_diff_infer_raw5_vs_f4": changed,
            "top1_diff_infer_raw5_vs_f4": top1_changed,
            "full_truth_bootstrap_vs_B4": user_bootstrap(u_f4, "strict", "b4"),
            "full_truth_bootstrap_vs_PM": user_bootstrap(u_f4, "strict", "pm"),
            **extra,
        }
        print(name, json.dumps(out[name], ensure_ascii=False), flush=True)
    (sub4 / "stage4_full_truth_p1_p5.json").write_text(json.dumps(out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
