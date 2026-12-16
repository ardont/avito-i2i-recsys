"""Stage 6A-Dense + Stage 6B + Stage 6C (avito_stage6_worktree, sub4).
1. Builds 18-cutoff Temporal Contact Graph (C + 24h <= T_fold, history_days=21).
2. Builds leakage-free pairwise dataset on real candidate pool (no target injection on test!).
3. Trains on (-5d, -6d) -> Evaluates on (-3d, -4d) with full-truth metrics & 6 segments:
   - StrictFillV2 (frozen baseline)
   - TCG18_Union
   - LogReg_6B (cheap interpretable contact probability baseline)
   - CatBoostClf_6B (contact probability)
   - CatBoostYeti_6C (YetiRank)
   - CatBoostPair_6C (PairLogitPairwise)
All Stage 6 models allow personal & new TCG candidates to compete freely for Top-10!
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
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from catboost import CatBoostClassifier, CatBoostRanker, Pool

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

MAIN_REPO = pathlib.Path(r"C:\Users\Maxim\Desktop\фокусы\хакатоны\тестовое рекомендашки авито")
SUB4 = MAIN_REPO / "artifacts" / "sub4"
msg_all = pl.read_parquet(SUB4 / "messages.parquet")
bucket_dirs = sorted((SUB4 / "hist").glob("b=*"))
proc = psutil.Process()

FEAT_COLS = [
    # User-item history features
    "is_personal", "views", "favs", "age_h", "v_1h", "v_6h", "v_24h", "v_72h", "span_h",
    "intent_val", "hist_len", "user_has_fav", "user_msgs_hist",
    # Temporal Contact Graph (anchor + multi-seed)
    "tcg_anc_smooth", "tcg_anc_lift", "tcg_anc_buyers", "tcg_anc_dt_h", "tcg_anc_fav_sm", "tcg_anc_rep_sm",
    "tcg_ms_score", "tcg_ms_max_sm", "tcg_ms_n_seeds", "tcg_ms_fav_sum", "tcg_ms_rep_sum",
    # Existing sources + Item/Segment
    "co_rank", "msg_rank", "ms5_rank", "ms20_rank", "b4_rank", "nearby_rank", "trend_rank",
    "pop_val", "conv_rate", "writers", "buyers", "same_loc", "pool_size", "n_sources",
]


def extract_fold_dataset(days_eval: int, dev_mod: int = 8, is_train: bool = False):
    t_eval = -days_eval * DAY
    cutoffs = [-d * DAY for d in range(days_eval + 1, 22)]  # Strictly C + 24h <= t_eval!
    for c in cutoffs:
        assert c + DAY <= t_eval
    t0 = time.monotonic()
    blocked_map = {
        u: set(items)
        for u, items in msg_all.filter(C("first_t") < t_eval).group_by("u").agg(C("i")).iter_rows()
    }
    user_msg_cnt = {
        u: cnt
        for u, cnt in msg_all.filter(C("first_t") < t_eval).group_by("u").len().iter_rows()
    }

    rows_feat = []
    q_meta = {}  # qid -> (u, a, truth_set, sf_v2_items, tcg_union_items, hbin, has_fav, top_set)
    qid_counter = 0

    for bdir in bucket_dirs:
        hb = pl.scan_parquet(str(bdir / "*.parquet"), hive_partitioning=False).collect(engine="streaming")
        for h in hb.partition_by(["m", "r"], include_key=False):
            past, cat, q, fut = fold(h, t_eval, dev_mod)
            if q.is_empty():
                continue
            tmap = {u: set(items) for u, items in fut.group_by("u").agg(C("i")).iter_rows()} if not fut.is_empty() else {}
            pool = set(cat["i"])
            pool_sz = len(pool)
            users = q["u"].unique()

            # Extended personal stats including 1h/6h/24h/72h views and span
            pers_raw = personal(past, users, t_eval)
            extra_v = defaultdict(dict)
            if users.len() > 0:
                vf = (
                    past.filter((C("e") == 0) & C("u").is_in(users.implode()))
                    .group_by("u", "i")
                    .agg(
                        (C("t") >= t_eval - 3600).sum().alias("v1h"),
                        (C("t") >= t_eval - 21600).sum().alias("v6h"),
                        (C("t") >= t_eval - DAY).sum().alias("v24h"),
                        (C("t") >= t_eval - 3 * DAY).sum().alias("v72h"),
                        ((C("t").max() - C("t").min()) / 3600.0).alias("span_h"),
                    )
                )
                for u_id, i_id, v1, v6, v24, v72, sp in vf.iter_rows():
                    extra_v[u_id][i_id] = (v1, v6, v24, v72, sp)

            ranks = popularity(past, cat, t_eval)
            pop = ranks["i"].to_list()
            item_stats = {
                r["i"]: (r["pop"], r["rate"], r["writers"], r["buyers"])
                for r in ranks.select("i", "pop", "rate", "writers", "buyers").iter_rows(named=True)
            }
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
                hist_items = [x["i"] for x in pers_raw[u] if x["i"] in pool and x["i"] not in banned]
                seeds5.update(hist_items[:4])
                seeds20.update(hist_items[:19])

            g_v2 = graph_v2(past, seeds20, t_eval, ranks, k=100, days=14)
            tcg = build_temporal_contact_graph(past, seeds5, t_eval, cutoffs, history_days=21, top_k=200)

            for row in q.iter_rows(named=True):
                u, a = row["u"], row["a"]
                banned = (blocked_map.get(u, set()) & pool) | {a}
                truth = (tmap.get(u, set()) & pool) - banned
                if is_train and not truth:
                    continue  # Train only on positive queries
                if not is_train and not truth:
                    continue  # Positive eval set (full-truth on pos queries)

                history = [x for x in pers_raw[u] if x["i"] in pool and x["i"] not in banned]
                hlen = len(history)
                has_fav = any(x["favs"] > 0 for x in history)
                hbin = "h0" if hlen == 0 else ("h1_3" if hlen <= 3 else ("h4_9" if hlen <= 9 else "h10p"))
                recent = [x["i"] for x in history]
                top_pairs = sorted([(intent(x, t_eval), x["i"], x) for x in history], key=lambda z: (-z[0], z[1]))
                top = [it for _, it, _ in top_pairs]
                top_set = set(top)
                intent_map = {it: sc for sc, it, _ in top_pairs}
                info_map = {x["i"]: x for x in history}
                trend = admissible(pop, banned, 500)
                nearby = admissible(local[loc[a]], banned, 100)
                b4 = list(dict.fromkeys(chain(top, trend)))[:500]
                co = admissible(g_v2[0].get(a, []), banned)
                msg = admissible(g_v2[1].get(a, []), banned)
                ms5 = admissible(multi([a] + recent[:4], g_v2), banned)
                ms20 = admissible(
                    fuse([(g.get(s, [])[:40], w / (1 + j * 0.35)) for j, s in enumerate([a] + recent[:19]) for g, w in zip(g_v2, [1, 1.8, 0.7])], 250),
                    banned,
                )
                sf_v2 = list(dict.fromkeys(chain(top, fuse([(ms5, 1.4), (co, 0.8), (nearby, 0.65), (trend, 0.45)]))))[:500]

                # Dense TCG score per candidate across [a] + recent[:4]
                tcg_ms_agg = defaultdict(lambda: [0.0, 0.0, set(), 0.0, 0.0])
                for j, s in enumerate([a] + recent[:4]):
                    dec = 1.0 / (1.0 + 0.35 * j)
                    for ch, cw in (("anchor2msg", 2.0), ("fav2msg", 2.2), ("rep2msg", 1.3), ("hist2msg", 1.0)):
                        for it, fd in tcg[ch].get(s, {}).items():
                            if it in pool and it not in banned:
                                agg = tcg_ms_agg[it]
                                agg[0] += dec * cw * fd["score"]
                                agg[1] = max(agg[1], fd["smooth_prob"])
                                agg[2].add(s)
                                if ch == "fav2msg":
                                    agg[3] += dec * fd["smooth_prob"]
                                elif ch == "rep2msg":
                                    agg[4] += dec * fd["smooth_prob"]

                tcg_list = sorted(tcg_ms_agg, key=lambda it: (-tcg_ms_agg[it][0], it))[:120]
                tcg_union = list(dict.fromkeys(chain(top, fuse([(ms5, 1.4), (tcg_list, 0.7), (co, 0.8), (nearby, 0.65), (trend, 0.45)]))))[:500]

                # Real candidate pool for scoring/training (up to 150 items)
                cand_pool = list(dict.fromkeys(chain(sf_v2[:120], ms20[:80], tcg_list[:60])))[:160]
                if not cand_pool:
                    continue

                qid = qid_counter
                qid_counter += 1
                q_meta[qid] = (u, a, truth, sf_v2, tcg_union, hbin, has_fav, top_set)

                rm_co = {it: idx + 1 for idx, it in enumerate(co[:100])}
                rm_msg = {it: idx + 1 for idx, it in enumerate(msg[:100])}
                rm_ms5 = {it: idx + 1 for idx, it in enumerate(ms5[:150])}
                rm_ms20 = {it: idx + 1 for idx, it in enumerate(ms20[:200])}
                rm_b4 = {it: idx + 1 for idx, it in enumerate(b4[:200])}
                rm_near = {it: idx + 1 for idx, it in enumerate(nearby[:100])}
                rm_tr = {it: idx + 1 for idx, it in enumerate(trend[:200])}
                anc_hist = tcg["hist2msg"].get(a, {})
                anc_fav = tcg["fav2msg"].get(a, {})
                anc_rep = tcg["rep2msg"].get(a, {})
                umsg = float(user_msg_cnt.get(u, 0))
                u_ev = extra_v.get(u, {})
                loc_a = loc[a]

                for it in cand_pool:
                    xi = info_map.get(it)
                    is_pers = 1.0 if xi is not None else 0.0
                    views = float(xi["views"]) if xi is not None else 0.0
                    favs = float(xi["favs"]) if xi is not None else 0.0
                    age_h = (t_eval - xi["t"]) / 3600.0 if xi is not None else 999.0
                    v1, v6, v24, v72, sp = u_ev.get(it, (0, 0, 0, 0, 0.0))
                    iv = intent_map.get(it, 0.0)

                    ah = anc_hist.get(it)
                    af = anc_fav.get(it)
                    ar = anc_rep.get(it)
                    agg = tcg_ms_agg.get(it)

                    rc = rm_co.get(it, 250)
                    rm = rm_msg.get(it, 250)
                    r5 = rm_ms5.get(it, 250)
                    r20 = rm_ms20.get(it, 250)
                    rb4 = rm_b4.get(it, 250)
                    rnr = rm_near.get(it, 250)
                    rtr = rm_tr.get(it, 250)
                    pop_v, rate_v, wr_v, buy_v = item_stats.get(it, (0.0, 0.0, 0, 0))
                    n_src = float((rc < 250) + (rm < 250) + (r5 < 250) + (r20 < 250) + (agg is not None) + (is_pers > 0))

                    rows_feat.append((
                        qid, u, it, int(it in truth),
                        is_pers, views, favs, age_h, float(v1), float(v6), float(v24), float(v72), float(sp),
                        iv, float(hlen), float(has_fav), umsg,
                        ah["smooth_prob"] if ah else 0.0,
                        ah["lift"] if ah else 0.0,
                        ah["buyers"] if ah else 0.0,
                        ah["mean_dt_h"] if ah else 48.0,
                        af["smooth_prob"] if af else 0.0,
                        ar["smooth_prob"] if ar else 0.0,
                        agg[0] if agg else 0.0,
                        agg[1] if agg else 0.0,
                        float(len(agg[2])) if agg else 0.0,
                        agg[3] if agg else 0.0,
                        agg[4] if agg else 0.0,
                        float(rc), float(rm), float(r5), float(r20), float(rb4), float(rnr), float(rtr),
                        float(pop_v), float(rate_v), float(wr_v), float(buy_v), float(loc.get(it, -1) == loc_a), float(pool_sz), n_src,
                    ))
        del hb
        gc.collect()

    cols = ["qid", "u", "i", "label"] + FEAT_COLS
    df = pl.DataFrame(rows_feat, schema=cols, orient="row")
    print(f"Extracted fold -{days_eval}d (train={is_train}) qids={qid_counter} rows={df.height} pos_labels={df['label'].sum()} in {round(time.monotonic()-t0,1)}s", flush=True)
    return df, q_meta


def eval_predictions(df, q_meta, score_dict_models):
    qids = df["qid"].to_numpy()
    items = df["i"].to_numpy()
    # Group candidate indices by qid fast
    order = np.argsort(qids, kind="stable")
    qids_s = qids[order]
    items_s = items[order]
    splits = np.flatnonzero(np.diff(qids_s)) + 1
    starts = np.concatenate(([0], splits))
    ends = np.concatenate((splits, [len(qids_s)]))

    all_models = ["StrictFillV2", "TCG18_Union"] + list(score_dict_models.keys())
    totals = {m: defaultdict(float) for m in all_models}
    seg = {m: {g: defaultdict(float) for g in ("h0", "h1_3", "h4_9", "h10p", "view_only", "has_fav")} for m in all_models}
    n_pos = len(q_meta)

    for s_idx, e_idx in zip(starts, ends):
        qid = int(qids_s[s_idx])
        u, a, truth, sf_v2, tcg_u, hbin, has_fav, top_set = q_meta[qid]
        cand_ids = items_s[s_idx:e_idx]
        idx_slice = order[s_idx:e_idx]

        pred_lists = {"StrictFillV2": sf_v2, "TCG18_Union": tcg_u}
        for mname, vec in score_dict_models.items():
            sc_vec = vec[idx_slice]
            rk = np.lexsort((cand_ids, -sc_vec))
            ranked = [int(cand_ids[j]) for j in rk]
            pred_lists[mname] = list(dict.fromkeys(chain(ranked, sf_v2)))[:500]

        for mname, plist in pred_lists.items():
            sc = score(plist, truth)
            tm = totals[mname]
            tm["ndcg10"] += sc[0]
            tm["oracle10"] += sc[1]
            tm["hr10"] += sc[2]
            tm["r10"] += sc[4]
            tm["r100"] += sc[7]
            tm["r200"] += sc[8]
            tm["novel_top10"] += len((truth & set(plist[:10])) - top_set)
            tm["seen_top10"] += len((truth & set(plist[:10])) & top_set)
            for g in (hbin, "has_fav" if has_fav else "view_only"):
                sg = seg[mname][g]
                sg["pos"] += 1
                sg["ndcg10"] += sc[0]
                sg["r100"] += sc[7]

    return {
        m: {
            "ndcg10": round(totals[m]["ndcg10"] / n_pos, 5),
            "oracle10": round(totals[m]["oracle10"] / n_pos, 5),
            "hr10": round(totals[m]["hr10"] / n_pos, 5),
            "r10": round(totals[m]["r10"] / n_pos, 5),
            "r100": round(totals[m]["r100"] / n_pos, 5),
            "r200": round(totals[m]["r200"] / n_pos, 5),
            "novel_top10": int(totals[m]["novel_top10"]),
            "seen_top10": int(totals[m]["seen_top10"]),
            "segments": {
                g: {
                    "pos": int(seg[m][g]["pos"]),
                    "ndcg10": round(seg[m][g]["ndcg10"] / max(1, seg[m][g]["pos"]), 5),
                }
                for g in ("h0", "h1_3", "h4_9", "h10p", "view_only", "has_fav")
            },
        }
        for m in all_models
    }


def main():
    t0 = time.monotonic()
    # Multi-fold training on -5d & -6d (with distinct query groups!)
    tr5, _ = extract_fold_dataset(5, dev_mod=4, is_train=True)
    tr6, _ = extract_fold_dataset(6, dev_mod=4, is_train=True)
    tr6 = tr6.with_columns((pl.col("qid") + 1_000_000).alias("qid"))
    tr = pl.concat([tr5, tr6]).sort(["qid", "i"])
    del tr5, tr6
    gc.collect()

    X_tr = tr.select(FEAT_COLS).to_numpy().astype(np.float32)
    y_tr = tr["label"].to_numpy()
    qid_tr = tr["qid"].to_numpy()

    # 1. LogisticRegression baseline
    scaler = StandardScaler()
    X_tr_s = np.nan_to_num(scaler.fit_transform(X_tr), 0.0)
    lr = LogisticRegression(C=0.2, max_iter=300, class_weight="balanced")
    lr.fit(X_tr_s, y_tr)

    # 2. CatBoostClassifier
    cb_clf = CatBoostClassifier(iterations=350, depth=6, learning_rate=0.06, l2_leaf_reg=8, thread_count=2, random_seed=42, allow_writing_files=False, verbose=0)
    cb_clf.fit(X_tr, y_tr)

    # 3. CatBoostRanker YetiRank & PairLogitPairwise
    pool_tr = Pool(X_tr, y_tr, group_id=qid_tr)
    cb_yeti = CatBoostRanker(iterations=350, depth=6, learning_rate=0.06, l2_leaf_reg=8, loss_function="YetiRank", thread_count=2, random_seed=42, allow_writing_files=False, verbose=0)
    cb_yeti.fit(pool_tr)

    cb_pair = CatBoostRanker(iterations=350, depth=6, learning_rate=0.06, l2_leaf_reg=8, loss_function="PairLogitPairwise:max_pairs=20", thread_count=2, random_seed=42, allow_writing_files=False, verbose=0)
    cb_pair.fit(pool_tr)

    imp = dict(sorted(zip(FEAT_COLS, cb_yeti.get_feature_importance(pool_tr).tolist()), key=lambda z: -z[1])[:15])
    print("Top-15 YetiRank features:", {k: round(v, 2) for k, v in imp.items()}, flush=True)

    out = {"train_rows": int(tr.height), "top_features": imp, "eval": {}}
    for d in (3, 4):
        ev_df, ev_meta = extract_fold_dataset(d, dev_mod=8, is_train=False)
        X_ev = ev_df.select(FEAT_COLS).to_numpy().astype(np.float32)
        X_ev_s = np.nan_to_num(scaler.transform(X_ev), 0.0)
        preds = {
            "LogReg_6B": lr.predict_proba(X_ev_s)[:, 1],
            "CatBoostClf_6B": cb_clf.predict_proba(X_ev)[:, 1],
            "CatBoostYeti_6C": cb_yeti.predict(X_ev),
            "CatBoostPair_6C": cb_pair.predict(X_ev),
        }
        res = eval_predictions(ev_df, ev_meta, preds)
        out["eval"][f"d{d}"] = res
        print(f"=== STAGE 6B/6C EVAL -{d}d (pos={len(ev_meta)}) ===", flush=True)
        for m, v in res.items():
            sg = v["segments"]
            print(
                f"  {m:16s} NDCG={v['ndcg10']:.5f} HR10={v['hr10']:.5f} R100={v['r100']:.5f} nov10={v['novel_top10']} seen10={v['seen_top10']} "
                f"[h0={sg['h0']['ndcg10']:.4f} h1-3={sg['h1_3']['ndcg10']:.4f} h4-9={sg['h4_9']['ndcg10']:.4f} h10+={sg['h10p']['ndcg10']:.4f} view={sg['view_only']['ndcg10']:.4f}]",
                flush=True,
            )
    out["seconds"] = round(time.monotonic() - t0, 1)
    out["peak_mb"] = int(proc.memory_info().rss // (1024 * 1024))
    (WORKTREE / "reports/stage6b_results.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("DONE STAGE 6B/6C!", flush=True)


if __name__ == "__main__":
    main()
