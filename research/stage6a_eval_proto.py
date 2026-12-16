"""Stage 6A Diagnostic Prototype (CPU/Low-Mem on sub4 -3d).
Strictly enforces C + 24h <= T (-3d): uses cutoffs C in [-10d..-4d].
Compares on identical queries: Strict Fill V2, B4, Multi20, Stage5_col_s12_k200,
Temporal Contact Graph (raw_count / cond_prob / smooth_prob / lift / combined), and Union (TCG + V2).
Measures additional Recall@10/50/100/200/500, unique new vs seen targets outside V2/Stage5, and 6 buyer segments.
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

WORKTREE = pathlib.Path(__file__).resolve().parent.parent
os.environ.setdefault("AVITO_CONFIG", str(WORKTREE / "configs" / "run_lowmem.json"))
sys.stdout.reconfigure(encoding="utf-8")
os.chdir(WORKTREE)
sys.path.insert(0, str(WORKTREE))

from src.validation import DAY, C, fold
from src.retrieval import graph as graph_v2, popularity, personal, multi, fuse, intent
from src.retrieval.temporal_contact import build_temporal_contact_graph
from src.inference import admissible
from src.metrics import score

# Read-only sub4 subset from main repo artifacts (never modifies Stage 5 files!)
MAIN_REPO = pathlib.Path(r"C:\Users\Maxim\Desktop\фокусы\хакатоны\тестовое рекомендашки авито")
SUB4 = MAIN_REPO / "artifacts" / "sub4"
msg_all = pl.read_parquet(SUB4 / "messages.parquet")
bucket_dirs = sorted((SUB4 / "hist").glob("b=*"))
proc = psutil.Process()


def run_stage6a(days_eval: int = 3, cutoff_days_back=(4, 5, 6, 7, 8, 9, 10), history_days: int = 14):
    t_eval = -days_eval * DAY
    cutoffs = [-d * DAY for d in cutoff_days_back]
    # Hard anti-leakage assertion: C + 24h <= t_eval
    for c in cutoffs:
        assert c + DAY <= t_eval, f"Leakage: {c} + {DAY} > {t_eval}"

    t0 = time.monotonic()
    peak_mb = proc.memory_info().rss // (1024 * 1024)
    blocked_map = {
        u: set(items)
        for u, items in msg_all.filter(C("first_t") < t_eval).group_by("u").agg(C("i")).iter_rows()
    }

    models = [
        "StrictFillV2",
        "B4",
        "Multi20",
        "TCG_count",
        "TCG_cond",
        "TCG_smooth",
        "TCG_lift",
        "TCG_comb",
        "Union_SF_TCG",
    ]
    totals = {m: defaultdict(float) for m in models}
    seg_stats = {m: {g: defaultdict(float) for g in ["h0", "h1_3", "h4_9", "h10p", "view_only", "has_fav"]} for m in models}
    extra_diag = defaultdict(int)
    n_reqs = n_pos = n_pairs = 0

    for bdir in bucket_dirs:
        hb = pl.scan_parquet(str(bdir / "*.parquet"), hive_partitioning=False).collect(engine="streaming")
        for h in hb.partition_by(["m", "r"], include_key=False):
            past, cat, q, fut = fold(h, t_eval, 8)
            if q.is_empty():
                continue
            tmap = {u: set(items) for u, items in fut.group_by("u").agg(C("i")).iter_rows()} if not fut.is_empty() else {}
            pool = set(cat["i"])
            users = q["u"].unique()
            p = personal(past, users, t_eval)
            ranks = popularity(past, cat, t_eval)
            pop = ranks["i"].to_list()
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

            g_v2 = graph_v2(past, seeds20, t_eval, ranks, k=100, days=14)
            # Temporal Contact Graph uses strictly events < t_eval and cutoffs C + 24h <= t_eval!
            tcg = build_temporal_contact_graph(past, seeds5, t_eval, cutoffs, history_days=history_days, top_k=200)
            peak_mb = max(peak_mb, proc.memory_info().rss // (1024 * 1024))

            for row in q.iter_rows(named=True):
                u, a = row["u"], row["a"]
                n_reqs += 1
                banned = (blocked_map.get(u, set()) & pool) | {a}
                history = [x for x in p[u] if x["i"] in pool and x["i"] not in banned]
                hlen = len(history)
                has_fav = any(x["favs"] > 0 for x in history)
                hbin = "h0" if hlen == 0 else ("h1_3" if hlen <= 3 else ("h4_9" if hlen <= 9 else "h10p"))
                recent = [x["i"] for x in history]
                top = [x["i"] for x in sorted(history, key=lambda x: -intent(x, t_eval))]
                top_set = set(top)
                trend = admissible(pop, banned, 500)
                nearby = admissible(local[loc[a]], banned, 100)

                b4 = list(dict.fromkeys(chain(top, trend)))[:500]
                co = admissible(g_v2[0].get(a, []), banned)
                ms5 = admissible(multi([a] + recent[:4], g_v2), banned)
                ms20 = admissible(
                    fuse([(g.get(s, [])[:40], w / (1 + j * 0.35)) for j, s in enumerate([a] + recent[:19]) for g, w in zip(g_v2, [1, 1.8, 0.7])], 250),
                    banned,
                )
                sf_v2 = list(dict.fromkeys(chain(top, fuse([(ms5, 1.4), (co, 0.8), (nearby, 0.65), (trend, 0.45)]))))[:500]

                # Aggregate TCG candidates across anchor + up to 4 recent valid seeds and 4 channels
                def tcg_rank(metric_key: str):
                    sc = defaultdict(float)
                    ch_weights = {"anchor2msg": 2.0, "fav2msg": 2.2, "rep2msg": 1.3, "hist2msg": 1.0}
                    for j, s in enumerate([a] + recent[:4]):
                        dec = 1.0 / (1.0 + 0.35 * j)
                        for ch, cw in ch_weights.items():
                            for it, fdict in tcg[ch].get(s, {}).items():
                                if it in pool and it not in banned:
                                    sc[it] += dec * cw * fdict[metric_key]
                    return sorted(sc, key=lambda it: (-sc[it], it))[:500]

                tcg_cnt = tcg_rank("count")
                tcg_cond = tcg_rank("cond_prob")
                tcg_smooth = tcg_rank("smooth_prob")
                tcg_lift = tcg_rank("lift")
                tcg_comb = tcg_rank("score")
                union_sf_tcg = list(dict.fromkeys(chain(top, fuse([(ms5, 1.4), (tcg_comb, 1.1), (co, 0.8), (nearby, 0.65), (trend, 0.45)]))))[:500]

                cands = {
                    "StrictFillV2": sf_v2,
                    "B4": b4,
                    "Multi20": ms20,
                    "TCG_count": tcg_cnt,
                    "TCG_cond": tcg_cond,
                    "TCG_smooth": tcg_smooth,
                    "TCG_lift": tcg_lift,
                    "TCG_comb": tcg_comb,
                    "Union_SF_TCG": union_sf_tcg,
                }
                truth = (tmap.get(u, set()) & pool) - banned
                if truth:
                    n_pos += 1
                    n_pairs += len(truth)
                    # Additional targets found by TCG_comb (top 200) NOT in StrictFillV2[:200] or Multi20[:200]
                    v2_200 = set(sf_v2[:200])
                    m20_200 = set(ms20[:200])
                    tcg_200 = set(tcg_comb[:200])
                    if tcg_comb:
                        extra_diag["tcg_nonempty_pos"] += 1
                    new_vs_v2 = (truth & tcg_200) - v2_200
                    new_vs_both = (truth & tcg_200) - (v2_200 | m20_200)
                    extra_diag["new_targets_in_tcg200_vs_v2"] += len(new_vs_v2)
                    extra_diag["new_novel_targets_in_tcg200_vs_v2"] += len(new_vs_v2 - top_set)
                    extra_diag["new_targets_vs_v2_and_m20"] += len(new_vs_both)

                    for mname, items in cands.items():
                        sc = score(items, truth)
                        tm = totals[mname]
                        tm["ndcg10"] += sc[0]
                        tm["oracle10"] += sc[1]
                        tm["hr10"] += sc[2]
                        tm["cov"] += sc[3]
                        tm["r10"] += sc[4]
                        tm["r20"] += sc[5]
                        tm["r50"] += sc[6]
                        tm["r100"] += sc[7]
                        tm["r200"] += sc[8]
                        tm["r500"] += sc[9]
                        for g in (hbin, "has_fav" if has_fav else "view_only"):
                            sg = seg_stats[mname][g]
                            sg["pos"] += 1
                            sg["ndcg10"] += sc[0]
                            sg["r100"] += sc[7]
                            sg["r200"] += sc[8]
        del hb
        gc.collect()

    elapsed = round(time.monotonic() - t0, 1)
    summary = []
    for mname in models:
        tm = totals[mname]
        summary.append({
            "model": mname,
            "ndcg10_pos": round(tm["ndcg10"] / n_pos, 5),
            "ndcg10_all": round(tm["ndcg10"] / n_reqs, 5),
            "oracle10": round(tm["oracle10"] / n_pos, 5),
            "hr10": round(tm["hr10"] / n_pos, 5),
            "cov_pos": round(tm["cov"] / n_pos, 4),
            "r10": round(tm["r10"] / n_pos, 5),
            "r50": round(tm["r50"] / n_pos, 5),
            "r100": round(tm["r100"] / n_pos, 5),
            "r200": round(tm["r200"] / n_pos, 5),
            "r500": round(tm["r500"] / n_pos, 5),
            "segments": {
                g: {
                    "pos": int(seg_stats[mname][g]["pos"]),
                    "ndcg10": round(seg_stats[mname][g]["ndcg10"] / max(1, seg_stats[mname][g]["pos"]), 5),
                    "r100": round(seg_stats[mname][g]["r100"] / max(1, seg_stats[mname][g]["pos"]), 5),
                    "r200": round(seg_stats[mname][g]["r200"] / max(1, seg_stats[mname][g]["pos"]), 5),
                }
                for g in ["h0", "h1_3", "h4_9", "h10p", "view_only", "has_fav"]
            },
        })
    return {
        "days_eval": days_eval,
        "cutoffs": list(cutoff_days_back),
        "history_days": history_days,
        "seconds": elapsed,
        "peak_mb": int(peak_mb),
        "requests": n_reqs,
        "pos": n_pos,
        "pairs": n_pairs,
        "extra_diag": dict(extra_diag),
        "results": summary,
    }


def main():
    res = run_stage6a(days_eval=3, cutoff_days_back=(4, 5, 6, 7, 8, 9, 10), history_days=14)
    print(f"=== STAGE 6A PROTOTYPE -3d ({res['seconds']}s, peak {res['peak_mb']}MB, pos={res['pos']}, pairs={res['pairs']}) ===")
    print("extra_diag:", res["extra_diag"])
    for r in res["results"]:
        sg = r["segments"]
        print(
            f"  {r['model']:15s} NDCG={r['ndcg10_pos']:.5f} HR10={r['hr10']:.5f} cov={r['cov_pos']:.3f} "
            f"R50={r['r50']:.5f} R100={r['r100']:.5f} R200={r['r200']:.5f} R500={r['r500']:.5f} "
            f"[h0={sg['h0']['ndcg10']:.4f} h1-3={sg['h1_3']['ndcg10']:.4f} view={sg['view_only']['ndcg10']:.4f}]"
        )
    out_dir = WORKTREE / "reports"
    out_dir.mkdir(exist_ok=True)
    (out_dir / "stage6a_proto_d3.json").write_text(json.dumps(res, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
