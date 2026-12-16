"""Stage 6 Modular & Checkpointed Pipeline (research/post-deadline-stage6).

Strict temporal isolation (C + 24h <= t_eval), per-bucket atomic Parquet checkpointing,
SHA-256 artifact manifests, single-model training & evaluation with CatBoost snapshots,
dual protocol reporting (pos_queries + all_queries + 6 segments + buyer paired bootstrap).
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import pathlib
import pickle
import sys
import time
from collections import defaultdict
from itertools import chain

import numpy as np
import polars as pl
import psutil

WORKTREE = pathlib.Path(__file__).resolve().parent.parent
os.environ.setdefault("AVITO_CONFIG", str(WORKTREE / "configs" / "run_lowmem.json"))
if str(WORKTREE) not in sys.path:
    sys.path.insert(0, str(WORKTREE))

from src.validation import DAY, C, fold
from src.retrieval import graph as graph_v2, popularity, personal, multi, fuse, intent
from src.retrieval.temporal_contact import build_temporal_contact_graph
from src.inference import admissible
from src.metrics import score

MAIN_REPO = pathlib.Path(r"C:\Users\Maxim\Desktop\фокусы\хакатоны\тестовое рекомендашки авито")
ART_ROOT = WORKTREE / "artifacts_stage6" / "v1"
REPORTS_ROOT = WORKTREE / "reports" / "stage6_v1"
PROC = psutil.Process()

FEAT_COLS = [
    # Personal history
    "is_personal", "is_strong_pers", "views", "favs", "age_h",
    "v_1h", "v_6h", "v_24h", "v_72h", "span_h",
    "intent_val", "hist_len", "user_has_fav", "user_msgs_hist",
    # Temporal Contact Graph (anchor + multi-seed)
    "tcg_anc_smooth", "tcg_anc_lift", "tcg_anc_buyers", "tcg_anc_dt_h", "tcg_anc_fav_sm", "tcg_anc_rep_sm",
    "tcg_ms_score", "tcg_ms_max_sm", "tcg_ms_n_seeds", "tcg_ms_fav_sum", "tcg_ms_rep_sum",
    # Baseline & Graph sources + heuristics
    "co_rank", "msg_rank", "ms5_rank", "ms20_rank", "b4_rank", "nearby_rank", "trend_rank",
    "sf_rank", "fill_score", "m4_score",
    # Item & segment stats
    "pop_val", "conv_rate", "writers", "buyers", "same_loc", "pool_size", "n_sources",
]

D_W = [1.0 / math.log2(i + 2) for i in range(10)]
IDEAL = [0.0] + list(np.cumsum(D_W))


def _atomic_write_text(path: pathlib.Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def _atomic_write_bytes(path: pathlib.Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(data)
    tmp.replace(path)


def _atomic_write_parquet(df: pl.DataFrame, path: pathlib.Path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    df.write_parquet(tmp)
    tmp.replace(path)
    return _sha256_file(path)


def _sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _log_event(event: dict) -> None:
    ART_ROOT.mkdir(parents=True, exist_ok=True)
    log_path = ART_ROOT / "stage_log.jsonl"
    rec = {"ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), **event}
    with log_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def _get_source_paths(source: str) -> tuple[pathlib.Path, list[pathlib.Path]]:
    if source == "sub4":
        base = MAIN_REPO / "artifacts" / "sub4"
        msg_path = base / "messages.parquet"
        hist_dirs = sorted((base / "hist").glob("b=*"), key=lambda p: int(p.name.split("=")[1]))
    elif source == "all48":
        base = MAIN_REPO / "artifacts"
        msg_path = base / "messages.parquet"
        hist_dirs = sorted((base / "history").glob("b=*"), key=lambda p: int(p.name.split("=")[1]))
    else:
        raise ValueError(f"Unknown source: {source}")
    if not msg_path.exists() or not hist_dirs:
        raise FileNotFoundError(f"Missing data for source={source} under {base}")
    return msg_path, hist_dirs


def _calc_mrr10(items: list[int], truth: set[int]) -> float:
    for idx, it in enumerate(items[:10]):
        if it in truth:
            return 1.0 / (idx + 1)
    return 0.0


def extract_fold(
    days_eval: int,
    dev_mod: int,
    mode: str,
    source: str = "sub4",
    history_days: int = 21,
    resume: bool = True,
) -> pathlib.Path:
    assert mode in ("train", "eval")
    t_eval = -days_eval * DAY
    cutoffs = [-d * DAY for d in range(days_eval + 1, 22)]
    for c in cutoffs:
        assert c + DAY <= t_eval, f"Temporal violation: {c} + {DAY} > {t_eval}"

    fold_dir = ART_ROOT / "folds" / f"{source}_d{days_eval}_m{dev_mod}_{mode}"
    done_marker = fold_dir / "fold_done.json"
    if resume and done_marker.exists():
        info = json.loads(done_marker.read_text(encoding="utf-8"))
        # Verify all part checksums before skipping
        ok = True
        for b_key, meta in info.get("parts", {}).items():
            fp_f = fold_dir / f"feat_b{b_key}.parquet"
            fp_q = fold_dir / f"qmeta_b{b_key}.parquet"
            if not (fp_f.exists() and fp_q.exists()):
                ok = False
                break
            if _sha256_file(fp_f) != meta["feat_sha256"] or _sha256_file(fp_q) != meta["qmeta_sha256"]:
                ok = False
                break
        if ok:
            print(f"[RESUME] Fold {fold_dir.name} already verified ({len(info['parts'])} parts, {info['total_rows']} rows)", flush=True)
            return fold_dir

    fold_dir.mkdir(parents=True, exist_ok=True)
    msg_path, hist_dirs = _get_source_paths(source)
    msg_all = pl.read_parquet(msg_path)
    blocked_map = {
        u: set(items)
        for u, items in msg_all.filter(C("first_t") < t_eval).group_by("u").agg(C("i")).iter_rows()
    }
    user_msg_cnt = {
        u: cnt
        for u, cnt in msg_all.filter(C("first_t") < t_eval).group_by("u").len().iter_rows()
    }
    del msg_all

    t0_fold = time.monotonic()
    parts_meta = {}
    total_rows = total_q = total_pos = 0
    peak_mb = int(PROC.memory_info().rss // (1024 * 1024))

    for bdir in hist_dirs:
        b_id = int(bdir.name.split("=")[1])
        part_meta_path = fold_dir / f"part_b{b_id}.meta.json"
        fp_feat = fold_dir / f"feat_b{b_id}.parquet"
        fp_qmeta = fold_dir / f"qmeta_b{b_id}.parquet"

        if resume and part_meta_path.exists() and fp_feat.exists() and fp_qmeta.exists():
            pm = json.loads(part_meta_path.read_text(encoding="utf-8"))
            if _sha256_file(fp_feat) == pm["feat_sha256"] and _sha256_file(fp_qmeta) == pm["qmeta_sha256"]:
                parts_meta[str(b_id)] = pm
                total_rows += pm["rows"]
                total_q += pm["queries"]
                total_pos += pm["pos_queries"]
                print(f"  [SKIP b={b_id}] verified ({pm['rows']} rows)", flush=True)
                continue

        tb0 = time.monotonic()
        hb = pl.scan_parquet(str(bdir / "*.parquet"), hive_partitioning=False).collect(engine="streaming")
        rows_feat = []
        rows_qmeta = []
        qid_local = 0

        for h in hb.partition_by(["m", "r"], include_key=False, maintain_order=True):
            past, cat, q, fut = fold(h, t_eval, dev_mod)
            if q.is_empty():
                continue
            q = q.sort(["u", "a"])
            tmap = {u: set(items) for u, items in fut.group_by("u").agg(C("i")).iter_rows()} if not fut.is_empty() else {}
            pool = set(cat["i"])
            pool_sz = len(pool)
            users = q["u"].unique()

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
            tcg = build_temporal_contact_graph(past, seeds5, t_eval, cutoffs, history_days=history_days, top_k=200)

            for row in q.iter_rows(named=True):
                u, a = row["u"], row["a"]
                banned = (blocked_map.get(u, set()) & pool) | {a}
                truth = (tmap.get(u, set()) & pool) - banned
                if mode == "train" and not truth:
                    continue

                history = [x for x in pers_raw[u] if x["i"] in pool and x["i"] not in banned]
                hlen = len(history)
                has_fav = any(x["favs"] > 0 for x in history)
                hbin = "h0" if hlen == 0 else ("h1_3" if hlen <= 3 else ("h4_9" if hlen <= 9 else "h10p"))
                recent = [x["i"] for x in history]
                top_pairs = sorted([(intent(x, t_eval), x["i"], x) for x in history], key=lambda z: (-z[0], z[1]))
                top = [it for _, it, _ in top_pairs]
                strong_top = [it for _, it, xi in top_pairs if xi["favs"] > 0 or xi["views"] >= 2 or (t_eval - xi["t"]) <= 21600]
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

                fill_sc = defaultdict(float)
                for src_list, w in ((ms5, 1.4), (co, 0.8), (nearby, 0.65), (trend, 0.45)):
                    for j, it in enumerate(src_list):
                        fill_sc[it] += w / (10 + j)
                m4_comp = dict(fill_sc)
                for it, p_sc in intent_map.items():
                    xi = info_map[it]
                    if xi["favs"] > 0 or xi["views"] >= 2 or (t_eval - xi["t"]) <= 21600:
                        m4_comp[it] = 100.0 + p_sc
                    else:
                        m4_comp[it] = fill_sc.get(it, 0.0) + 1.8 * math.log1p(p_sc * 4.0)
                m4_list = sorted(m4_comp, key=lambda it: (-m4_comp[it], it))[:500]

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

                cand_pool = list(dict.fromkeys(chain(sf_v2[:120], ms20[:80], tcg_list[:60])))[:160]
                if not cand_pool:
                    continue

                qid = (b_id * 1_000_000) + qid_local
                qid_local += 1
                if truth:
                    total_pos += 1
                rows_qmeta.append((
                    qid, int(u), int(a), hbin, bool(has_fav), len(truth),
                    [int(x) for x in sorted(truth)],
                    [int(x) for x in top],
                    [int(x) for x in strong_top],
                    [int(x) for x in sf_v2],
                    [int(x) for x in m4_list],
                    [int(x) for x in tcg_union],
                ))

                rm_co = {it: idx + 1 for idx, it in enumerate(co[:100])}
                rm_msg = {it: idx + 1 for idx, it in enumerate(msg[:100])}
                rm_ms5 = {it: idx + 1 for idx, it in enumerate(ms5[:150])}
                rm_ms20 = {it: idx + 1 for idx, it in enumerate(ms20[:200])}
                rm_b4 = {it: idx + 1 for idx, it in enumerate(b4[:200])}
                rm_near = {it: idx + 1 for idx, it in enumerate(nearby[:100])}
                rm_tr = {it: idx + 1 for idx, it in enumerate(trend[:200])}
                rm_sf = {it: idx + 1 for idx, it in enumerate(sf_v2[:200])}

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
                    is_strong = 1.0 if (xi is not None and (xi["favs"] > 0 or xi["views"] >= 2 or (t_eval - xi["t"]) <= 21600)) else 0.0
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
                    rsf = rm_sf.get(it, 250)
                    pop_v, rate_v, wr_v, buy_v = item_stats.get(it, (0.0, 0.0, 0, 0))
                    n_src = float((rc < 250) + (rm < 250) + (r5 < 250) + (r20 < 250) + (agg is not None) + (is_pers > 0))

                    rows_feat.append((
                        qid, int(u), int(it), 1 if it in truth else 0,
                        is_pers, is_strong, views, favs, age_h,
                        float(v1), float(v6), float(v24), float(v72), float(sp),
                        float(iv), float(hlen), float(has_fav), umsg,
                        float(ah["smooth_prob"]) if ah else 0.0,
                        float(ah["lift"]) if ah else 0.0,
                        float(ah["buyers"]) if ah else 0.0,
                        float(ah["mean_dt_h"]) if ah else 48.0,
                        float(af["smooth_prob"]) if af else 0.0,
                        float(ar["smooth_prob"]) if ar else 0.0,
                        float(agg[0]) if agg else 0.0,
                        float(agg[1]) if agg else 0.0,
                        float(len(agg[2])) if agg else 0.0,
                        float(agg[3]) if agg else 0.0,
                        float(agg[4]) if agg else 0.0,
                        float(rc), float(rm), float(r5), float(r20), float(rb4), float(rnr), float(rtr),
                        float(rsf), float(fill_sc.get(it, 0.0)), float(m4_comp.get(it, 0.0)),
                        float(pop_v), float(rate_v), float(wr_v), float(buy_v), float(loc.get(it, -1) == loc_a), float(pool_sz), n_src,
                    ))

        del hb
        gc.collect()

        schema_f = {"qid": pl.Int64, "u": pl.Int32, "i": pl.Int32, "label": pl.Int8}
        for c_name in FEAT_COLS:
            schema_f[c_name] = pl.Float32
        df_f = pl.DataFrame(rows_feat, schema=schema_f, orient="row") if rows_feat else pl.DataFrame(schema=schema_f)

        schema_q = {
            "qid": pl.Int64, "u": pl.Int32, "a": pl.Int32, "hbin": pl.Utf8, "has_fav": pl.Boolean,
            "n_truth": pl.Int32,
            "truth_items": pl.List(pl.Int32),
            "top_items": pl.List(pl.Int32),
            "strong_top_items": pl.List(pl.Int32),
            "sf_v2_items": pl.List(pl.Int32),
            "m4_items": pl.List(pl.Int32),
            "tcg_union_items": pl.List(pl.Int32),
        }
        df_q = pl.DataFrame(rows_qmeta, schema=schema_q, orient="row") if rows_qmeta else pl.DataFrame(schema=schema_q)

        f_sha = _atomic_write_parquet(df_f, fp_feat)
        q_sha = _atomic_write_parquet(df_q, fp_qmeta)
        b_peak = int(PROC.memory_info().rss // (1024 * 1024))
        peak_mb = max(peak_mb, b_peak)
        pm = {
            "bucket": b_id,
            "rows": df_f.height,
            "queries": df_q.height,
            "pos_queries": int(df_q.filter(C("n_truth") > 0).height),
            "pos_labels": int(df_f["label"].sum()) if df_f.height else 0,
            "seconds": round(time.monotonic() - tb0, 2),
            "peak_mb": b_peak,
            "feat_sha256": f_sha,
            "qmeta_sha256": q_sha,
        }
        _atomic_write_text(part_meta_path, json.dumps(pm, indent=2))
        parts_meta[str(b_id)] = pm
        total_rows += pm["rows"]
        total_q += pm["queries"]
        print(
            f"  [b={b_id}] q={pm['queries']} (pos={pm['pos_queries']}) rows={pm['rows']} pos_lbl={pm['pos_labels']} "
            f"{pm['seconds']}s rss={b_peak}MB",
            flush=True,
        )
        del rows_feat, rows_qmeta, df_f, df_q
        gc.collect()

    done_info = {
        "fold_days": days_eval,
        "dev_mod": dev_mod,
        "mode": mode,
        "source": source,
        "history_days": history_days,
        "cutoffs_days_back": [d for d in range(days_eval + 1, 22)],
        "total_rows": total_rows,
        "total_queries": total_q,
        "total_pos_queries": total_pos,
        "seconds": round(time.monotonic() - t0_fold, 2),
        "peak_mb": peak_mb,
        "parts": parts_meta,
    }
    _atomic_write_text(done_marker, json.dumps(done_info, indent=2))
    _log_event({"stage": "extract", "fold": fold_dir.name, "rows": total_rows, "queries": total_q, "pos_queries": total_pos, "seconds": done_info["seconds"], "peak_mb": peak_mb})
    print(f"[EXTRACT DONE] {fold_dir.name}: q={total_q} (pos={total_pos}) rows={total_rows} in {done_info['seconds']}s peak={peak_mb}MB", flush=True)
    return fold_dir


def _load_folds_features(
    fold_dirs: list[pathlib.Path],
    feat_cols: list[str] | None = None,
    exclude_mod8: bool = False,
    cand_filter: str = "all",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    cols = feat_cols or FEAT_COLS
    dfs = []
    for idx, fdir in enumerate(fold_dirs):
        lf = pl.scan_parquet(str(fdir / "feat_b*.parquet"))
        if exclude_mod8:
            lf = lf.filter((pl.col("u") % 8) != 0)
        if cand_filter == "no_tcg_only":
            lf = lf.filter((pl.col("sf_rank") < 250) | (pl.col("ms20_rank") < 250))
        df = lf.collect()
        if df.is_empty():
            continue
        df = df.with_columns((pl.col("qid") + idx * 100_000_000).alias("qid"))
        dfs.append(df)
    full = pl.concat(dfs).sort(["qid", "i"])
    X = full.select(cols).to_numpy().astype(np.float32)
    y = full["label"].to_numpy().astype(np.int32)
    qid = full["qid"].to_numpy().astype(np.int64)
    u = full["u"].to_numpy().astype(np.int32)
    item = full["i"].to_numpy().astype(np.int32)
    return X, y, qid, u, item


def _select_feat_cols(feature_set: str) -> list[str]:
    if feature_set == "full":
        return list(FEAT_COLS)
    if feature_set == "no_tcg":
        return [c for c in FEAT_COLS if not c.startswith("tcg_")]
    raise ValueError(f"Unknown feature_set: {feature_set}")


def train_model(
    model_name: str,
    train_folds: list[int],
    source: str = "sub4",
    dev_mod: int = 4,
    seed: int = 42,
    threads: int = 2,
    iterations: int = 350,
    max_pairs: int = 10,
    feature_set: str = "full",
    exclude_mod8: bool = False,
    cand_filter: str = "all",
) -> pathlib.Path:
    models_dir = ART_ROOT / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    feat_cols = _select_feat_cols(feature_set)
    ftag = "_".join(map(str, train_folds))
    extra = (
        ("" if feature_set == "full" else f"_{feature_set}")
        + ("_noev8" if exclude_mod8 else "")
        + ("" if cand_filter == "all" else f"_{cand_filter}")
    )
    tag = f"{model_name}_{source}_f{ftag}_m{dev_mod}{extra}_s{seed}"
    fold_dirs = [ART_ROOT / "folds" / f"{source}_d{d}_m{dev_mod}_train" for d in train_folds]
    for fd in fold_dirs:
        if not (fd / "fold_done.json").exists():
            raise FileNotFoundError(f"Missing extracted fold: {fd}")

    t0 = time.monotonic()
    X, y, qid, _, _ = _load_folds_features(fold_dirs, feat_cols=feat_cols, exclude_mod8=exclude_mod8, cand_filter=cand_filter)
    load_s = round(time.monotonic() - t0, 2)
    t_fit = time.monotonic()
    n_groups = int(len(np.unique(qid)))
    pos_cnt = int(y.sum())
    print(f"[TRAIN {tag}] rows={len(y)} pos={pos_cnt} groups={n_groups} feats={len(feat_cols)} cand={cand_filter} load={load_s}s", flush=True)

    meta = {
        "model_name": model_name,
        "tag": tag,
        "feature_set": feature_set,
        "exclude_mod8": exclude_mod8,
        "cand_filter": cand_filter,
        "train_folds": train_folds,
        "source": source,
        "dev_mod": dev_mod,
        "seed": seed,
        "threads": threads,
        "rows": int(len(y)),
        "pos_labels": pos_cnt,
        "groups": n_groups,
        "feat_cols": feat_cols,
    }

    if model_name == "logreg":
        from sklearn.linear_model import LogisticRegression
        from sklearn.preprocessing import StandardScaler
        scaler = StandardScaler()
        Xs = np.nan_to_num(scaler.fit_transform(X), 0.0)
        clf = LogisticRegression(C=0.2, max_iter=300, class_weight="balanced", random_state=seed)
        clf.fit(Xs, y)
        mpath = models_dir / f"{tag}.pkl"
        _atomic_write_bytes(mpath, pickle.dumps({"scaler": scaler, "model": clf, "feat_cols": feat_cols}))
        coefs = sorted(zip(feat_cols, clf.coef_[0].tolist()), key=lambda z: -abs(z[1]))
        meta["top_weights"] = [[k, round(v, 5)] for k, v in coefs[:20]]
    elif model_name == "lgb_lambdarank":
        import lightgbm as lgb
        _, group_sizes = np.unique(qid, return_counts=True)
        ranker = lgb.LGBMRanker(
            objective="lambdarank",
            n_estimators=iterations,
            learning_rate=0.05,
            num_leaves=31,
            min_child_samples=40,
            subsample=0.8,
            colsample_bytree=0.8,
            n_jobs=threads,
            random_state=seed,
            verbose=-1,
        )
        ranker.fit(X, y, group=group_sizes)
        mpath = models_dir / f"{tag}.pkl"
        _atomic_write_bytes(mpath, pickle.dumps({"model": ranker, "feat_cols": feat_cols}))
        imp = ranker.feature_importances_.tolist()
        meta["top_importance"] = [[k, round(float(v), 3)] for k, v in sorted(zip(feat_cols, imp), key=lambda z: -z[1])[:20]]
    else:
        from catboost import CatBoostClassifier, CatBoostRanker, Pool
        snap = str(models_dir / f"{tag}.cb_snapshot")
        if model_name == "cb_clf":
            m = CatBoostClassifier(
                iterations=iterations, depth=6, learning_rate=0.06, l2_leaf_reg=8,
                thread_count=threads, random_seed=seed, verbose=50,
                train_dir=str(models_dir / f"{tag}_tmp"),
                save_snapshot=True, snapshot_file=snap, snapshot_interval=15,
            )
            m.fit(X, y)
            imp = m.get_feature_importance().tolist()
        elif model_name in ("cb_yeti", "cb_pair_compact", "cb_pairwise", "cb_qsm"):
            pool = Pool(X, y, group_id=qid)
            if model_name == "cb_yeti":
                loss = "YetiRank"
            elif model_name == "cb_pair_compact":
                loss = "PairLogit"
            elif model_name == "cb_qsm":
                loss = "QuerySoftMax"
            else:
                loss = f"PairLogitPairwise:max_pairs={max_pairs}"
            m = CatBoostRanker(
                iterations=iterations, depth=6, learning_rate=0.06, l2_leaf_reg=8,
                loss_function=loss, thread_count=threads, random_seed=seed, verbose=50,
                train_dir=str(models_dir / f"{tag}_tmp"),
                save_snapshot=True, snapshot_file=snap, snapshot_interval=15,
            )
            m.fit(pool)
            imp = m.get_feature_importance(pool).tolist()
        else:
            raise ValueError(f"Unknown model: {model_name}")

        mpath = models_dir / f"{tag}.cbm"
        tmp_cbm = mpath.with_name(mpath.name + ".tmp")
        m.save_model(str(tmp_cbm))
        tmp_cbm.replace(mpath)
        meta["top_importance"] = [[k, round(v, 3)] for k, v in sorted(zip(feat_cols, imp), key=lambda z: -z[1])[:20]]

    meta["fit_seconds"] = round(time.monotonic() - t_fit, 2)
    meta["total_seconds"] = round(time.monotonic() - t0, 2)
    meta["peak_mb"] = int(PROC.memory_info().rss // (1024 * 1024))
    meta["artifact_sha256"] = _sha256_file(mpath)
    meta["artifact_path"] = str(mpath)
    _atomic_write_text(models_dir / f"{tag}.meta.json", json.dumps(meta, indent=2, ensure_ascii=False))
    _log_event({"stage": "train", "tag": tag, "fit_seconds": meta["fit_seconds"], "peak_mb": meta["peak_mb"], "sha256": meta["artifact_sha256"]})
    print(f"[TRAIN DONE] {tag}: fit={meta['fit_seconds']}s peak={meta['peak_mb']}MB saved={mpath.name}", flush=True)
    return mpath


def _predict_with_artifact(model_path: pathlib.Path, X: np.ndarray) -> np.ndarray:
    if model_path.suffix == ".pkl":
        obj = pickle.loads(model_path.read_bytes())
        if "scaler" in obj:
            Xs = np.nan_to_num(obj["scaler"].transform(X), 0.0)
            return obj["model"].predict_proba(Xs)[:, 1]
        return obj["model"].predict(X)
    from catboost import CatBoostClassifier, CatBoostRanker
    meta = json.loads(model_path.with_name(model_path.stem + ".meta.json").read_text(encoding="utf-8"))
    if meta["model_name"] == "cb_clf":
        m = CatBoostClassifier()
        m.load_model(str(model_path))
        return m.predict_proba(X)[:, 1]
    m = CatBoostRanker()
    m.load_model(str(model_path))
    return m.predict(X)


def _paired_bootstrap(deltas_by_user: dict[int, list[float]], n_boot: int = 1000, seed: int = 42) -> dict:
    if not deltas_by_user:
        return {"mean_delta": 0.0, "ci95": [0.0, 0.0], "p_gt_0": 0.5, "n_users": 0, "user_mean_delta": 0.0}
    u_sums = np.array([float(np.sum(v)) for v in deltas_by_user.values()], dtype=np.float64)
    u_cnts = np.array([len(v) for v in deltas_by_user.values()], dtype=np.float64)
    u_means = u_sums / np.maximum(1.0, u_cnts)
    n = len(u_sums)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    # Cluster bootstrap preserving exact query-average NDCG (ratio estimator over buyers)
    q_samples = u_sums[idx].sum(axis=1) / np.maximum(1.0, u_cnts[idx].sum(axis=1))
    u_samples = u_means[idx].mean(axis=1)
    return {
        "mean_delta": round(float(u_sums.sum() / max(1.0, u_cnts.sum())), 6),
        "ci95": [round(float(np.percentile(q_samples, 2.5)), 6), round(float(np.percentile(q_samples, 97.5)), 6)],
        "p_gt_0": round(float((q_samples > 0).mean()), 4),
        "user_mean_delta": round(float(u_means.mean()), 6),
        "user_p_gt_0": round(float((u_samples > 0).mean()), 4),
        "n_users": int(n),
        "n_queries": int(u_cnts.sum()),
    }


def eval_model(
    model_tag: str,
    eval_fold: int,
    source: str = "sub4",
    dev_mod: int = 8,
) -> pathlib.Path:
    models_dir = ART_ROOT / "models"
    mpath = models_dir / f"{model_tag}.pkl"
    if not mpath.exists():
        mpath = models_dir / f"{model_tag}.cbm"
    if not mpath.exists():
        raise FileNotFoundError(f"Model artifact not found for tag={model_tag}")

    fdir = ART_ROOT / "folds" / f"{source}_d{eval_fold}_m{dev_mod}_eval"
    if not (fdir / "fold_done.json").exists():
        raise FileNotFoundError(f"Missing eval fold: {fdir}")

    meta = json.loads(mpath.with_name(mpath.stem + ".meta.json").read_text(encoding="utf-8"))
    feat_cols = meta.get("feat_cols", FEAT_COLS)
    cand_filter = meta.get("cand_filter", "all")

    t0 = time.monotonic()
    lf_f = pl.scan_parquet(str(fdir / "feat_b*.parquet"))
    if cand_filter == "no_tcg_only":
        lf_f = lf_f.filter((pl.col("sf_rank") < 250) | (pl.col("ms20_rank") < 250))
    df_f = lf_f.collect()
    df_q = pl.scan_parquet(str(fdir / "qmeta_b*.parquet")).collect()

    # Exact cand_pool vs full ground truth pair check
    lf_all_eval = pl.scan_parquet(str(fdir / "feat_b*.parquet")).filter(pl.col("label") == 1).select("qid", "i", "sf_rank", "ms20_rank").collect()
    gt_in_cand160 = lf_all_eval.height
    gt_in_base_cands = lf_all_eval.filter((pl.col("sf_rank") < 250) | (pl.col("ms20_rank") < 250)).height
    gt_only_tcg = gt_in_cand160 - gt_in_base_cands

    X = df_f.select(feat_cols).to_numpy().astype(np.float32)
    t_inf0 = time.monotonic()
    preds = _predict_with_artifact(mpath, X)
    infer_s = round(time.monotonic() - t_inf0, 3)

    qids = df_f["qid"].to_numpy()
    items = df_f["i"].to_numpy()
    order = np.argsort(qids, kind="stable")
    qids_s = qids[order]
    items_s = items[order]
    preds_s = preds[order]
    splits = np.flatnonzero(np.diff(qids_s)) + 1
    starts = np.concatenate(([0], splits))
    ends = np.concatenate((splits, [len(qids_s)]))

    cand_by_q = {}
    for s_idx, e_idx in zip(starts, ends):
        qid = int(qids_s[s_idx])
        c_ids = items_s[s_idx:e_idx]
        c_sc = preds_s[s_idx:e_idx]
        rk = np.lexsort((c_ids, -c_sc))
        cand_by_q[qid] = [int(c_ids[j]) for j in rk]

    variant_names = ("StrictFillV2", "M4", "TCG18_Union", f"{model_tag}_full", f"{model_tag}_hybrid_keep_strong")
    acc_pos = {m: defaultdict(float) for m in variant_names}
    acc_all = {m: defaultdict(float) for m in variant_names}
    seg_pos = {m: {g: defaultdict(float) for g in ("h0", "h1_3", "h4_9", "h10p", "view_only", "has_fav")} for m in variant_names}
    user_deltas_vs_v2 = {m: defaultdict(list) for m in variant_names if m != "StrictFillV2"}

    n_all = n_pos = n_pairs = 0
    for row in df_q.iter_rows(named=True):
        qid = row["qid"]
        u = row["u"]
        truth = set(row["truth_items"])
        sf_v2 = row["sf_v2_items"]
        m4 = row["m4_items"]
        tcg_u = row["tcg_union_items"]
        top_set = set(row["top_items"])
        strong_top = row["strong_top_items"]
        ranked = cand_by_q.get(qid, [])

        ml_full = list(dict.fromkeys(chain(ranked, sf_v2)))[:500]
        ml_hyb = list(dict.fromkeys(chain(strong_top, ranked, sf_v2)))[:500]
        plists = {
            "StrictFillV2": sf_v2,
            "M4": m4,
            "TCG18_Union": tcg_u,
            f"{model_tag}_full": ml_full,
            f"{model_tag}_hybrid_keep_strong": ml_hyb,
        }
        n_all += 1
        if truth:
            n_pos += 1
            n_pairs += len(truth)
        sf_ndcg = score(sf_v2, truth)[0] if truth else 0.0

        for mname, plist in plists.items():
            sc = score(plist, truth)
            mrr = _calc_mrr10(plist, truth) if truth else 0.0
            for target_dict in (acc_all[mname],) + ((acc_pos[mname],) if truth else ()):
                target_dict["ndcg10"] += sc[0]
                target_dict["oracle10"] += sc[1]
                target_dict["hr10"] += sc[2]
                target_dict["cov"] += sc[3]
                target_dict["r10"] += sc[4]
                target_dict["r50"] += sc[6]
                target_dict["r100"] += sc[7]
                target_dict["r200"] += sc[8]
                target_dict["mrr10"] += mrr
                if truth:
                    target_dict["novel_top10"] += len((truth & set(plist[:10])) - top_set)
                    target_dict["seen_top10"] += len((truth & set(plist[:10])) & top_set)
            if truth:
                for g in (row["hbin"], "has_fav" if row["has_fav"] else "view_only"):
                    sg = seg_pos[mname][g]
                    sg["pos"] += 1
                    sg["ndcg10"] += sc[0]
                    sg["r100"] += sc[7]
                if mname != "StrictFillV2":
                    user_deltas_vs_v2[mname][u].append(sc[0] - sf_ndcg)

    def summarize(d: dict, denom: int) -> dict:
        denom = max(1, denom)
        return {
            "ndcg10": round(d["ndcg10"] / denom, 5),
            "oracle10": round(d["oracle10"] / denom, 5),
            "hr10": round(d["hr10"] / denom, 5),
            "mrr10": round(d["mrr10"] / denom, 5),
            "r10": round(d["r10"] / denom, 5),
            "r50": round(d["r50"] / denom, 5),
            "r100": round(d["r100"] / denom, 5),
            "r200": round(d["r200"] / denom, 5),
            "cov": round(d["cov"] / denom, 5),
            "novel_top10": int(d["novel_top10"]),
            "seen_top10": int(d["seen_top10"]),
        }

    out = {
        "model_tag": model_tag,
        "eval_fold": -eval_fold,
        "source": source,
        "dev_mod": dev_mod,
        "n_all_queries": n_all,
        "n_pos_queries": n_pos,
        "n_pos_pairs": n_pairs,
        "gt_in_cand160_pairs": int(gt_in_cand160),
        "gt_in_base_cands_pairs": int(gt_in_base_cands),
        "gt_only_tcg_pairs": int(gt_only_tcg),
        "cand_filter": cand_filter,
        "infer_seconds": infer_s,
        "total_seconds": round(time.monotonic() - t0, 2),
        "peak_mb": int(PROC.memory_info().rss // (1024 * 1024)),
        "pos_queries": {},
        "all_queries": {},
    }
    for mname in variant_names:
        pq = summarize(acc_pos[mname], n_pos)
        pq["segments"] = {
            g: {
                "pos": int(seg_pos[mname][g]["pos"]),
                "ndcg10": round(seg_pos[mname][g]["ndcg10"] / max(1, seg_pos[mname][g]["pos"]), 5),
                "r100": round(seg_pos[mname][g]["r100"] / max(1, seg_pos[mname][g]["pos"]), 5),
            }
            for g in ("h0", "h1_3", "h4_9", "h10p", "view_only", "has_fav")
        }
        if mname != "StrictFillV2":
            pq["bootstrap_vs_v2"] = _paired_bootstrap(user_deltas_vs_v2[mname])
        out["pos_queries"][mname] = pq
        out["all_queries"][mname] = summarize(acc_all[mname], n_all)

    REPORTS_ROOT.mkdir(parents=True, exist_ok=True)
    rpath = REPORTS_ROOT / f"eval_{model_tag}_d{eval_fold}_{source}.json"
    _atomic_write_text(rpath, json.dumps(out, indent=2, ensure_ascii=False))
    _log_event({"stage": "eval", "tag": model_tag, "fold": -eval_fold, "infer_s": infer_s, "peak_mb": out["peak_mb"], "report": str(rpath)})

    print(f"=== EVAL -{eval_fold}d ({source}, all={n_all}, pos={n_pos}, pairs={n_pairs}, infer={infer_s}s) ===", flush=True)
    for mname in variant_names:
        v = out["pos_queries"][mname]
        va = out["all_queries"][mname]
        bs = v.get("bootstrap_vs_v2", {})
        bs_s = f" dV2={bs['mean_delta']:+.5f} p>0={bs['p_gt_0']:.3f}" if bs else ""
        print(
            f"  {mname:34s} POS_NDCG={v['ndcg10']:.5f} ALL_NDCG={va['ndcg10']:.5f} HR10={v['hr10']:.5f} MRR10={v['mrr10']:.5f} R50={v['r50']:.5f} R100={v['r100']:.5f}{bs_s}",
            flush=True,
        )
    return rpath


def _score_predictions(df_f: pl.DataFrame, df_q: pl.DataFrame, score_dict: dict[str, np.ndarray], eval_fold: int, source: str, dev_mod: int, label_prefix: str) -> dict:
    qids = df_f["qid"].to_numpy()
    items = df_f["i"].to_numpy()
    sf_ranks = df_f["sf_rank"].to_numpy()
    ms20_ranks = df_f["ms20_rank"].to_numpy()
    order = np.argsort(qids, kind="stable")
    qids_s = qids[order]
    items_s = items[order]
    splits = np.flatnonzero(np.diff(qids_s)) + 1
    starts = np.concatenate(([0], splits))
    ends = np.concatenate((splits, [len(qids_s)]))

    ranked_by_m = {m: {} for m in score_dict}
    for m, vec in score_dict.items():
        vec_s = vec[order]
        for s_idx, e_idx in zip(starts, ends):
            qid = int(qids_s[s_idx])
            c_ids = items_s[s_idx:e_idx]
            c_sc = vec_s[s_idx:e_idx]
            rk = np.lexsort((c_ids, -c_sc))
            ranked_by_m[m][qid] = [int(c_ids[j]) for j in rk]

    all_eval_pos = pl.scan_parquet(str((ART_ROOT / "folds" / f"{source}_d{eval_fold}_m{dev_mod}_eval") / "feat_b*.parquet")).filter(pl.col("label") == 1).select("sf_rank", "ms20_rank").collect()
    gt_in_cand160 = all_eval_pos.height
    gt_in_base_cands = all_eval_pos.filter((pl.col("sf_rank") < 250) | (pl.col("ms20_rank") < 250)).height

    variant_names = ["StrictFillV2", "M4", "TCG18_Union"]
    for m in score_dict:
        variant_names.extend([f"{m}_full", f"{m}_hybrid_keep_strong"])

    acc_pos = {m: defaultdict(float) for m in variant_names}
    acc_all = {m: defaultdict(float) for m in variant_names}
    seg_pos = {m: {g: defaultdict(float) for g in ("h0", "h1_3", "h4_9", "h10p", "view_only", "has_fav")} for m in variant_names}
    user_deltas_vs_v2 = {m: defaultdict(list) for m in variant_names if m != "StrictFillV2"}

    n_all = n_pos = n_pairs = 0
    for row in df_q.iter_rows(named=True):
        qid = row["qid"]
        u = row["u"]
        truth = set(row["truth_items"])
        sf_v2 = row["sf_v2_items"]
        m4 = row["m4_items"]
        tcg_u = row["tcg_union_items"]
        top_set = set(row["top_items"])
        strong_top = row["strong_top_items"]
        plists = {"StrictFillV2": sf_v2, "M4": m4, "TCG18_Union": tcg_u}
        for m in score_dict:
            rk = ranked_by_m[m].get(qid, [])
            plists[f"{m}_full"] = list(dict.fromkeys(chain(rk, sf_v2)))[:500]
            plists[f"{m}_hybrid_keep_strong"] = list(dict.fromkeys(chain(strong_top, rk, sf_v2)))[:500]

        n_all += 1
        if truth:
            n_pos += 1
            n_pairs += len(truth)
        sf_ndcg = score(sf_v2, truth)[0] if truth else 0.0

        for mname, plist in plists.items():
            sc = score(plist, truth)
            mrr = _calc_mrr10(plist, truth) if truth else 0.0
            for td in (acc_all[mname],) + ((acc_pos[mname],) if truth else ()):
                td["ndcg10"] += sc[0]; td["oracle10"] += sc[1]; td["hr10"] += sc[2]; td["cov"] += sc[3]
                td["r10"] += sc[4]; td["r50"] += sc[6]; td["r100"] += sc[7]; td["r200"] += sc[8]; td["mrr10"] += mrr
                if truth:
                    td["novel_top10"] += len((truth & set(plist[:10])) - top_set)
                    td["seen_top10"] += len((truth & set(plist[:10])) & top_set)
            if truth:
                for g in (row["hbin"], "has_fav" if row["has_fav"] else "view_only"):
                    sg = seg_pos[mname][g]; sg["pos"] += 1; sg["ndcg10"] += sc[0]; sg["r100"] += sc[7]
                if mname != "StrictFillV2":
                    user_deltas_vs_v2[mname][u].append(sc[0] - sf_ndcg)

    def summarize(d: dict, denom: int) -> dict:
        denom = max(1, denom)
        return {
            "ndcg10": round(d["ndcg10"] / denom, 5), "oracle10": round(d["oracle10"] / denom, 5),
            "hr10": round(d["hr10"] / denom, 5), "mrr10": round(d["mrr10"] / denom, 5),
            "r10": round(d["r10"] / denom, 5), "r50": round(d["r50"] / denom, 5),
            "r100": round(d["r100"] / denom, 5), "r200": round(d["r200"] / denom, 5),
            "cov": round(d["cov"] / denom, 5), "novel_top10": int(d["novel_top10"]), "seen_top10": int(d["seen_top10"]),
        }

    out = {
        "model_tag": label_prefix, "eval_fold": -eval_fold, "source": source, "dev_mod": dev_mod,
        "n_all_queries": n_all, "n_pos_queries": n_pos, "n_pos_pairs": n_pairs,
        "gt_in_cand160_pairs": int(gt_in_cand160), "gt_in_base_cands_pairs": int(gt_in_base_cands),
        "gt_only_tcg_pairs": int(gt_in_cand160 - gt_in_base_cands),
        "pos_queries": {}, "all_queries": {},
    }
    for mname in variant_names:
        pq = summarize(acc_pos[mname], n_pos)
        pq["segments"] = {g: {"pos": int(seg_pos[mname][g]["pos"]), "ndcg10": round(seg_pos[mname][g]["ndcg10"] / max(1, seg_pos[mname][g]["pos"]), 5), "r100": round(seg_pos[mname][g]["r100"] / max(1, seg_pos[mname][g]["pos"]), 5)} for g in ("h0", "h1_3", "h4_9", "h10p", "view_only", "has_fav")}
        if mname != "StrictFillV2":
            pq["bootstrap_vs_v2"] = _paired_bootstrap(user_deltas_vs_v2[mname])
        out["pos_queries"][mname] = pq
        out["all_queries"][mname] = summarize(acc_all[mname], n_all)
    return out


def eval_blend(
    model_tags: list[str],
    eval_fold: int,
    source: str = "sub4",
    dev_mod: int = 8,
    sf_weights: tuple[float, ...] = (0.0, 0.25, 0.5, 1.0, 1.5),
) -> pathlib.Path:
    models_dir = ART_ROOT / "models"
    fdir = ART_ROOT / "folds" / f"{source}_d{eval_fold}_m{dev_mod}_eval"
    df_f = pl.scan_parquet(str(fdir / "feat_b*.parquet")).collect()
    df_q = pl.scan_parquet(str(fdir / "qmeta_b*.parquet")).collect()

    z_preds = {}
    for tag in model_tags:
        mp = models_dir / f"{tag}.pkl"
        if not mp.exists():
            mp = models_dir / f"{tag}.cbm"
        meta = json.loads(mp.with_name(mp.stem + ".meta.json").read_text(encoding="utf-8"))
        X = df_f.select(meta.get("feat_cols", FEAT_COLS)).to_numpy().astype(np.float32)
        raw = _predict_with_artifact(mp, X)
        std = float(np.std(raw)) or 1.0
        z_preds[tag] = (raw - float(np.mean(raw))) / std

    sf_prior = np.where(df_f["sf_rank"].to_numpy() < 250, 1.0 / (10.0 + df_f["sf_rank"].to_numpy()), 0.0)
    sf_prior_z = (sf_prior - float(np.mean(sf_prior))) / (float(np.std(sf_prior)) or 1.0)
    ml_avg = np.mean(list(z_preds.values()), axis=0)

    score_dict = {"ml_eq_avg": ml_avg}
    for w in sf_weights:
        score_dict[f"blend_sf_{w:.2f}".replace(".", "p")] = ml_avg + w * sf_prior_z
    out = _score_predictions(df_f, df_q, score_dict, eval_fold, source, dev_mod, "blend_" + "_vs_".join(m.split("_")[0] for m in model_tags))
    REPORTS_ROOT.mkdir(parents=True, exist_ok=True)
    rpath = REPORTS_ROOT / f"eval_blend_{'_'.join(model_tags)}_d{eval_fold}_{source}.json"
    _atomic_write_text(rpath, json.dumps(out, indent=2, ensure_ascii=False))
    print(f"=== BLEND EVAL -{eval_fold}d ({','.join(model_tags)}) gt160={out['gt_in_cand160_pairs']}/{out['n_pos_pairs']} only_tcg={out['gt_only_tcg_pairs']} ===", flush=True)
    for m, v in out["pos_queries"].items():
        bs = v.get("bootstrap_vs_v2", {})
        bs_s = f" qdV2={bs['mean_delta']:+.5f} p={bs['p_gt_0']:.3f}" if bs else ""
        print(f"  {m:34s} POS={v['ndcg10']:.5f} ALL={out['all_queries'][m]['ndcg10']:.5f} HR10={v['hr10']:.5f} MRR10={v['mrr10']:.5f} R50={v['r50']:.5f} R100={v['r100']:.5f}{bs_s}", flush=True)
    return rpath


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)

    pe = sub.add_parser("extract")
    pe.add_argument("--fold", type=int, required=True)
    pe.add_argument("--dev-mod", type=int, default=8)
    pe.add_argument("--mode", choices=("train", "eval"), required=True)
    pe.add_argument("--source", choices=("sub4", "all48"), default="sub4")
    pe.add_argument("--no-resume", action="store_true")

    pt = sub.add_parser("train")
    pt.add_argument("--model", choices=("logreg", "cb_clf", "cb_yeti", "cb_pair_compact", "cb_pairwise", "cb_qsm", "lgb_lambdarank"), required=True)
    pt.add_argument("--train-folds", default="6,5")
    pt.add_argument("--dev-mod", type=int, default=4)
    pt.add_argument("--source", choices=("sub4", "all48"), default="sub4")
    pt.add_argument("--seed", type=int, default=42)
    pt.add_argument("--threads", type=int, default=2)
    pt.add_argument("--iterations", type=int, default=350)
    pt.add_argument("--max-pairs", type=int, default=10)
    pt.add_argument("--feature-set", choices=("full", "no_tcg"), default="full")
    pt.add_argument("--exclude-mod8", action="store_true")
    pt.add_argument("--cand-filter", choices=("all", "no_tcg_only"), default="all")

    pv = sub.add_parser("eval")
    pv.add_argument("--model-tag", required=True)
    pv.add_argument("--eval-fold", type=int, required=True)
    pv.add_argument("--dev-mod", type=int, default=8)
    pv.add_argument("--source", choices=("sub4", "all48"), default="sub4")

    pb = sub.add_parser("eval-blend")
    pb.add_argument("--model-tags", required=True)
    pb.add_argument("--eval-fold", type=int, required=True)
    pb.add_argument("--dev-mod", type=int, default=8)
    pb.add_argument("--source", choices=("sub4", "all48"), default="sub4")

    args = p.parse_args()
    if args.cmd == "extract":
        extract_fold(args.fold, args.dev_mod, args.mode, args.source, resume=not args.no_resume)
    elif args.cmd == "train":
        folds = [int(x) for x in args.train_folds.split(",")]
        train_model(args.model, folds, args.source, args.dev_mod, args.seed, args.threads, args.iterations, args.max_pairs, args.feature_set, args.exclude_mod8, args.cand_filter)
    elif args.cmd == "eval":
        eval_model(args.model_tag, args.eval_fold, args.source, args.dev_mod)
    elif args.cmd == "eval-blend":
        eval_blend(args.model_tags.split(","), args.eval_fold, args.source, args.dev_mod)


if __name__ == "__main__":
    main()
