# Set thread limits before importing Polars and numerical libraries.
# ruff: noqa: E402
import os
import json
import time
import threading
import shutil
import gc
import hashlib
import math
from pathlib import Path
from collections import defaultdict, Counter
from itertools import chain

ALGO_VERSION = "strict_fill_v2"
CODE_FILES = (
    "pipeline.py",
    "src/retrieval/__init__.py",
    "src/inference/__init__.py",
    "src/validation/__init__.py",
)
CANDIDATE_MODELS = ("B4", "personal_multi", "strict_fill", "strict_fill_m4")

cfg = json.loads(Path(os.environ.get("AVITO_CONFIG", "configs/run.json")).read_text())
for var in (
    "POLARS_MAX_THREADS",
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
):
    os.environ[var] = str(cfg["threads"])
import psutil
from src.metrics import score, NAMES
from src.validation import (
    C,
    K,
    RAW,
    CACHE,
    DAY,
    load_bucket,
    fold,
    queries,
    partition,
    pl,
)
from src.retrieval import graph, popularity, personal, multi, fuse, intent
from src.inference import admissible, validate_row, publish

report = Path("reports")
report.mkdir(exist_ok=True)
peak = 0
proc = psutil.Process()


def monitor():
    global peak
    while True:
        peak = max(peak, proc.memory_info().rss // 2**20)
        if peak > cfg["rss_limit_mb"]:
            print("memory limit exceeded", peak, flush=True)
            os._exit(8)
        time.sleep(0.2)


def save(path, data):
    tmp = path.with_suffix(".partial")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf8")
    tmp.replace(path)


def _data_sig(mode):
    names = ["history.parquet", "catalog.parquet"]
    if mode in ("final",):
        names.append("requests_extra.parquet")
    elif mode in ("base", "preview"):
        names.append("requests.parquet")
    sig = {}
    for name in names:
        fp = RAW / name
        if fp.exists():
            st = fp.stat()
            sig[name] = [st.st_size, int(st.st_mtime_ns)]
    return sig


def cache_signature(mode, days=0, choice="B4"):
    code_h = hashlib.sha256()
    for rel in CODE_FILES:
        fp = Path(rel)
        if fp.exists():
            code_h.update(fp.read_bytes())
    algo_cfg = {k: cfg.get(k) for k in ("buckets", "dev_mod", "seed")}
    cfg_h = hashlib.sha256(json.dumps(algo_cfg, sort_keys=True).encode()).hexdigest()
    return {
        "algo_version": ALGO_VERSION,
        "mode": mode,
        "days": days,
        "choice": choice,
        "code_sha256": code_h.hexdigest(),
        "config_hash": cfg_h,
        "data_sig": _data_sig(mode),
    }


def configured_choice(explicit=None):
    if explicit:
        return explicit
    sel = report / "selection.json"
    if sel.exists():
        return json.loads(sel.read_text(encoding="utf8"))["winner"]
    return cfg.get("default_choice", "strict_fill")


def select_winner(dev_results, cat_metrics=None):
    scores = {
        r["model_id"]: r["ndcg10"]
        for r in dev_results
        if r["model_id"] in CANDIDATE_MODELS
    }
    if cat_metrics is not None:
        scores["cat"] = cat_metrics["ndcg10"]
    return max(scores.items(), key=lambda kv: (kv[1], kv[0] == "strict_fill"))[0]


def select_graph_seeds(q, p, pool, blocked, mode):
    """Collect identical filtered recent-history seeds for validation and inference."""
    n_hist = 19 if mode == "dev" else 4
    seeds = set(q["a"])
    for row in q.iter_rows(named=True):
        u, a = row["u"], row["a"]
        banned = (blocked.get(u, set()) & pool) | {a}
        hist_items = [x["i"] for x in p[u] if x["i"] in pool and x["i"] not in banned]
        seeds.update(hist_items[:n_hist])
    return seeds


def segment(
    h, cat, q, targets, blocked, t, mode, state, features, graph_file=None, days=14
):
    valid = bool(t)
    training = time.monotonic()
    pool = set(cat["i"])
    users = q["u"].unique()
    p = personal(h, users, t)
    ranks = popularity(h, cat, t)
    pop = ranks["i"].to_list()
    loc = dict(cat.iter_rows())
    local = defaultdict(list)
    for i in pop:
        if len(local[loc[i]]) < 100:
            local[loc[i]].append(i)
    seeds = select_graph_seeds(q, p, pool, blocked, mode)
    if mode == "base":
        graphs = ({}, {}, {})
    elif graph_file is not None and graph_file.exists():
        graphs = [
            {int(i): ids for i, ids in g.items()}
            for g in json.loads(graph_file.read_text())
        ]
    else:
        graphs = graph(h, seeds, t, ranks, days=days)
        if graph_file is not None:
            tmp = graph_file.with_suffix(".tmp")
            tmp.write_text(json.dumps(graphs, separators=(",", ":")))
            tmp.replace(graph_file)
    if valid:
        alternatives = {
            name: ranks.sort([key, "i"], descending=[True, False])["i"]
            .head(700)
            .to_list()
            for name, key in [
                ("B0", "v86400"),
                ("B1", "msg"),
                ("6h", "v21600"),
                ("3d", "v259200"),
                ("7d", "v604800"),
            ]
        }
        rates = dict(ranks.select("i", "rate").iter_rows())
        recent = set(h.filter(C("t") >= t - 7 * DAY)["i"])
    state["train"] += time.monotonic() - training
    st = time.monotonic()
    batch = []
    matrices = []

    def flush():
        if not batch:
            return
        import numpy as np

        probs = classifier.predict_proba(
            np.asarray(matrices, dtype=np.float32), thread_count=4
        )[:, 1]
        k = 0
        for rid, anchor, ids, excluded in batch:
            scores = probs[k : k + len(ids)]
            k += len(ids)
            chosen = [
                i for _, i in sorted(zip(scores, ids), key=lambda p: (-p[0], p[1]))[:10]
            ]
            validate_row(anchor, chosen, pool, excluded)
            state["rows"].append((rid, " ".join(map(str, chosen))))
        matrices.clear()
        batch.clear()

    if not valid and mode != "base":
        rates = dict(ranks.select("i", "rate").iter_rows())
    for row in q.iter_rows(named=True):
        u, a = row["u"], row["a"]
        banned = (blocked.get(u, set()) & pool) | {a}
        history = [x for x in p[u] if x["i"] in pool and x["i"] not in banned]
        views = [x["i"] for x in history if x["views"]]
        fav = [x["i"] for x in history if x["favs"]]
        recent_items = [x["i"] for x in history]
        top = [x["i"] for x in sorted(history, key=lambda x: -intent(x, t))]
        size = 500 if valid or mode != "base" else 30
        trend = admissible(pop, banned, size)
        nearby = admissible(local[loc[a]], banned, 100)
        base = list(dict.fromkeys(chain(top, trend)))[:size]
        if mode == "base":
            items = base[:10]
        else:
            co, msg, vf = [admissible(g.get(a, []), banned) for g in graphs]

            def many(n):
                return admissible(multi([a] + recent_items[: n - 1], graphs), banned)

            ms = many(5)

            def blend(sources):
                return fuse([(top[:100], 4), (trend, 0.45), (nearby, 0.65)] + sources)

            mix = blend([(co, 1), (msg, 1.7), (ms, 1.4), (vf, 0.5)])
            if not valid and state["choice"] == "cat":
                lookup = {x["i"]: x for x in history}
                positions = [
                    {i: j + 1 for j, i in enumerate(ids[:100])}
                    for ids in [top, co, msg, ms, trend]
                ]
                for i in mix[:100]:
                    x = lookup.get(i, {})
                    matrices.append(
                        (
                            rates[i],
                            int(loc[i] == loc[a]),
                            x.get("views", 0),
                            x.get("favs", 0),
                            t - x.get("t", t + 1),
                            *(r.get(i, 101) for r in positions),
                        )
                    )
                if mix:
                    batch.append((row["request_id"], a, mix[:100], banned))
                else:
                    validate_row(a, [], pool, banned)
                    state["rows"].append((row["request_id"], ""))
                if len(batch) >= min(512, cfg["batch_size"]):
                    flush()
                continue
            fill_pool = fuse([(ms, 1.4), (co, 0.8), (nearby, 0.65), (trend, 0.45)])
            models = {
                "B4": base,
                "mix": mix,
                "personal_loc": blend([]),
                "personal_co": blend([(co, 1)]),
                "personal_msg": blend([(msg, 1.7)]),
                "personal_multi": blend([(ms, 1.4)]),
                "strict_fill": list(dict.fromkeys(chain(top, fill_pool)))[:500],
            }
            if state["choice"] == "strict_fill_m4" or valid:
                fill_sc = defaultdict(float)
                for src, w in ((ms, 1.4), (co, 0.8), (nearby, 0.65), (trend, 0.45)):
                    for j, it in enumerate(src):
                        fill_sc[it] += w / (10 + j)
                comp = dict(fill_sc)
                for xi in history:
                    it = xi["i"]
                    p_sc = intent(xi, t)
                    if xi["favs"] > 0 or xi["views"] >= 2 or (t - xi["t"]) <= 21600:
                        comp[it] = 100.0 + p_sc
                    else:
                        comp[it] = fill_sc.get(it, 0.0) + 1.8 * math.log1p(p_sc * 4.0)
                models["strict_fill_m4"] = sorted(comp, key=lambda it: (-comp[it], it))[:500]
            if not valid:
                items = models[state["choice"]][:10]
            else:
                models.update(
                    {k: admissible(v, banned) for k, v in alternatives.items()}
                )
                models.update(
                    B2=views,
                    B3=top,
                    favorites=fav,
                    co=co,
                    directed=msg,
                    view_fav=vf,
                    multi5=ms,
                    location=nearby,
                    rrf=fuse([(v, 1) for v in [top, ms, co, msg, nearby, trend]]),
                )
                if mode == "dev":
                    models.update({f"multi{n}": many(n) for n in (3, 10, 20)})
                truth = (targets.get(u, set()) & pool) - banned
                stats = state["stats"]
                stats["requests"] += 1
                stats["positive"] += bool(truth)
                stats["pairs"] += len(truth)
                stats["raw"] += len(targets.get(u, set()) - banned)
                stats["active7"] += len(truth & recent)
                stats["union"] += len(
                    truth.intersection(set(chain(top, ms, co, msg, vf, trend, nearby)))
                )
                stats["p" + str(min(len(truth), 4))] += 1
                for name, ids in models.items():
                    acc = state["models"].setdefault(name, [0.0] * len(NAMES))
                    if truth:
                        for j, v in enumerate(score(ids, truth)):
                            acc[j] += v
                        stats["hits_" + name] += len(truth.intersection(ids[:100]))
                        stats["extra_" + name] += len(
                            (truth - set(base[:100])).intersection(ids[:100])
                        )
                    else:
                        acc[3] += bool(ids)
                if truth:
                    lookup = {x["i"]: x for x in history}
                    for i in truth:
                        x = lookup.get(i)
                        stats["views"] += i in views
                        stats["favs"] += i in fav
                        stats["novel"] += not x
                        stats["repeat"] += bool(x and x["views"] > 1)
                        stats["last6"] += bool(
                            x and x["last"] is not None and x["last"] >= t - 21600
                        )
                        stats["same_loc"] += loc[a] == loc[i]
                        stats["rate_sum"] += rates[i]
                    for key in [
                        "small" if len(pool) < 10000 else "large",
                        "active" if len(history) >= 5 else "light",
                    ]:
                        stats[key] += 1
                        stats[key + "_ndcg"] += score(mix, truth)[0]
                    if mode in ("dev", "train", "hold"):
                        positions = [
                            {i: j + 1 for j, i in enumerate(ids[:100])}
                            for ids in [top, co, msg, ms, trend]
                        ]
                        for i in mix[:100]:
                            x = lookup.get(i, {})
                            features.append(
                                (
                                    u,
                                    a,
                                    i,
                                    int(i in truth),
                                    rates[i],
                                    int(loc[i] == loc[a]),
                                    x.get("views", 0),
                                    x.get("favs", 0),
                                    t - x.get("t", t + 1),
                                    *(r.get(i, 101) for r in positions),
                                )
                            )
                continue
        validate_row(a, items, pool, banned)
        state["rows"].append((row["request_id"], " ".join(map(str, items))))
    flush()
    state["infer"] += time.monotonic() - st


def mapping(frame):
    return {u: set(items) for u, items in frame.group_by("u").agg(C("i")).iter_rows()}


def bucket(b, t, mode, qall, messages, choice, dest):
    st = time.monotonic()
    state = dict(rows=[], models={}, stats=Counter(), train=0, infer=0, choice=choice)
    features = []
    h = load_bucket("history", b)
    if t:
        keys = (
            h.filter(
                (C("t") < t)
                & (C("t") >= t - 21600)
                & (C("e") == 0)
                & (C("u") % cfg["dev_mod"] == 0)
            )
            .select(*K, "u")
            .unique()
        )
        cat = None
    else:
        cat = load_bucket("catalog", b)
        keys = qall.join(cat.select(C("i").alias("a"), *K), on="a")
    banned = mapping(
        messages.filter(C("first_t") < t)
        .join(keys.select("u").unique(), on="u", how="semi")
        .select("u", "i")
    )
    hs = h.join(keys.select(K).unique(), on=K, how="semi").partition_by(
        K, as_dict=True, include_key=False
    )
    del h
    if not t:
        cats = cat.partition_by(K, as_dict=True, include_key=False)
        del cat
    for key, req in keys.partition_by(K, as_dict=True, include_key=False).items():
        if key in hs:
            events = hs.pop(key)
        else:
            events = pl.DataFrame(
                schema=dict(u=pl.Int32, t=pl.Int32, e=pl.Int8, i=pl.Int32, l=pl.Int32)
            )
        if t:
            past, pool, q, future = fold(events, t, cfg["dev_mod"])
            targets = mapping(future)
        else:
            past, pool, q, targets = events, cats.pop(key), req, {}
        edge_dir = dest / "edges"
        edge_dir.mkdir(exist_ok=True)
        graph_file = edge_dir / f"{b}_{key[0]}_{key[1]}.json"
        segment(past, pool, q, targets, banned, t, mode, state, features, graph_file)
    if features:
        names = "user anchor item label rate same_loc views favs age personal co msg multi trend".split()
        pl.DataFrame(features, schema=names, orient="row").write_parquet(
            dest / f"features{b}.parquet"
        )
    state.update(seconds=time.monotonic() - st, peak_mb=peak)
    save(dest / f"{b}.json", state)
    print(
        mode,
        t,
        b,
        round(state["seconds"], 2),
        peak,
        proc.memory_info().rss // 2**20,
        flush=True,
    )
    gc.collect()


def run(mode, days=0, choice="B4"):
    t = -days * DAY
    dest = CACHE / f"{mode}{days}_{choice}"
    sig = cache_signature(mode, days, choice)
    run_meta = dest / "run_meta.json"
    if dest.exists() and (
        not run_meta.exists() or json.loads(run_meta.read_text(encoding="utf8")) != sig
    ):
        shutil.rmtree(dest)
    dest.mkdir(exist_ok=True, parents=True)
    save(run_meta, sig)
    q = (
        None
        if t
        else queries(
            pl.read_parquet(
                RAW
                / (
                    "requests.parquet"
                    if mode in ("base", "preview")
                    else "requests_extra.parquet"
                )
            )
        )
    )
    messages = pl.read_parquet(CACHE / "messages.parquet")
    totals = Counter()
    models = {}
    rows = []
    for b in range(
        min(12, cfg["buckets"]) if mode in ("train", "hold") else cfg["buckets"]
    ):
        path = dest / f"{b}.json"
        if not path.exists():
            bucket(b, t, mode, q, messages, choice, dest)
        part = json.loads(path.read_text(encoding="utf8"))
        rows.extend(part["rows"])
        totals.update(part["stats"])
        for key in ["seconds", "train", "infer"]:
            totals[key] += part[key]
        totals["peak_mb"] = max(totals["peak_mb"], part["peak_mb"])
        for name, vec in part["models"].items():
            acc = models.setdefault(name, [0.0] * len(NAMES))
            for j, x in enumerate(vec):
                acc[j] += x
    if not t:
        validation = publish(rows, mode == "final")
        if mode == "base":
            shutil.copyfile("submission/answer.csv", "submission/baseline.csv")
        save(
            report / f"{mode}_validation.json",
            dict(files=validation, resources=totals, model=choice),
        )
        save(dest / "cache_meta.json", sig)
        print(validation, flush=True)
        return
    results = []
    for name, vec in models.items():
        result = dict(
            model_id=name,
            fold=-days,
            configuration=json.dumps(cfg),
            train_seconds=totals["train"],
            inference_seconds=totals["infer"],
            peak_ram_mb=totals["peak_mb"],
        )
        for j, k in enumerate(NAMES):
            result[k] = vec[j] / max(
                1, totals["requests" if k == "coverage" else "positive"]
            )
            result[k + "_all"] = vec[j] / totals["requests"]
        result["gain"] = result["ndcg10"] - models["B4"][0] / max(1, totals["positive"])
        result["extra_pairs"] = totals["extra_" + name]
        results.append(result)
    save(report / f"{mode}{days}.json", dict(stats=totals, results=results))
    save(dest / "cache_meta.json", sig)
    print(mode, days, totals["requests"], totals["positive"], flush=True)
    return results


def complete(mode, days=0, choice="B4"):
    root = CACHE / f"{mode}{days}_{choice}"
    meta = root / "cache_meta.json"
    count = min(12, cfg["buckets"]) if mode in ("train", "hold") else cfg["buckets"]
    result = f"{mode}{days}.json" if days else f"{mode}_validation.json"
    return (
        (report / result).exists()
        and meta.exists()
        and json.loads(meta.read_text(encoding="utf8")) == cache_signature(mode, days, choice)
        and all((root / f"{b}.json").exists() for b in range(count))
    )


def rerank(mode, days):
    from rank import evaluate

    dest = report / f"cat_{mode}.json"
    if not dest.exists() or dest.stat().st_mtime < max(
        (CACHE / "rank.cbm").stat().st_mtime,
        (report / f"{mode}{days}.json").stat().st_mtime,
    ):
        metrics = evaluate(classifier, mode, days)
        metrics["peak_mb"] = peak
        save(dest, metrics)
    metrics = json.loads(dest.read_text())
    print(mode, metrics, flush=True)
    return metrics


def main(reselect=False):
    global classifier
    threading.Thread(target=monitor, daemon=True).start()
    partition(cfg)
    if not complete("base", 0):
        run("base")
    if not complete("dev", 3):
        run("dev", 3)
    cfg["dev_mod"] = 2
    if not complete("train", 5):
        run("train", 5)
    cfg["dev_mod"] = 8
    import rank

    st = time.monotonic()
    classifier = rank.fit()
    if (
        not (report / "fit.json").exists()
        or rank.MODEL.stat().st_mtime > (report / "fit.json").stat().st_mtime
    ):
        save(
            report / "fit.json",
            dict(
                seconds=time.monotonic() - st,
                peak_mb=peak,
                importance=dict(
                    zip(
                        rank.FIELDS,
                        classifier.get_feature_importance(thread_count=4).tolist(),
                    )
                ),
            ),
        )
    cb = rerank("dev", 3)
    sel_path = report / "selection.json"
    if reselect or not sel_path.exists():
        dev = json.loads((report / "dev3.json").read_text())["results"]
        winner = select_winner(dev, cb)
        save(sel_path, dict(winner=winner))
    else:
        winner = configured_choice()
    if not complete("hold", 1):
        run("hold", 1)
    rerank("hold", 1)
    if not (
        complete("final", 0, winner)
        and Path("submission/answer_extra.csv").exists()
        and Path("submission/answer.csv").exists()
    ):
        run("final", choice=winner)
    print("DONE", winner, peak)


if __name__ == "__main__":
    main()
