"""Cross-time classifier. Keep identifiers out of the model."""

import numpy as np
from catboost import CatBoostClassifier
from src.metrics import score, NAMES
from src.validation import C, pl, CACHE, DAY, load_bucket
from pathlib import Path
import time
import json

MODEL = CACHE / "rank.cbm"
FIELDS = "rate same_loc views favs age personal co msg multi trend".split()


def load():
    return CatBoostClassifier().load_model(str(MODEL))


def fit():
    if MODEL.exists():
        return load()
    frame = pl.read_parquet(str(CACHE / "train5_B4/features*.parquet"))
    model = CatBoostClassifier(
        iterations=200,
        depth=6,
        learning_rate=0.08,
        l2_leaf_reg=5,
        thread_count=4,
        random_seed=42,
        allow_writing_files=False,
        verbose=50,
    )
    model.fit(frame.select(FIELDS).to_numpy(), frame["label"].to_numpy())
    model.save_model(str(MODEL))
    return model


def evaluate(model, mode, days):
    # Reconstruct denominators from original events, including targets outside top 100.
    start = time.monotonic()
    t = -days * DAY
    root = CACHE / f"{mode}{days}_B4"
    totals = json.loads(Path(f"reports/{mode}{days}.json").read_text())["stats"]
    messages = pl.read_parquet(CACHE / "messages.parquet").filter(C("first_t") < t)
    scores = np.zeros(len(NAMES))
    pairs = queries = 0
    for path in sorted(root.glob("features*.parquet")):
        b = int(path.stem[8:])
        x = pl.read_parquet(path)
        # Match each anchor to its segment using only pre-cutoff views.
        h = load_bucket("history", b)
        keys = x.select(C("user").alias("u"), C("anchor").alias("a")).unique()
        before = h.filter(C("t") < t)
        anchors = (
            before.filter((C("e") == 0) & (C("t") >= t - 21600))
            .rename({"i": "a"})
            .join(keys, on=["u", "a"], how="semi")
            .select("u", "a", "m", "r")
            .unique()
        )
        truth = (
            h.filter((C("t") >= t) & (C("t") < t + DAY) & (C("e") == 2))
            .join(anchors, on=["u", "m", "r"])
            .filter(C("i") != C("a"))
            .join(messages, on=["u", "i"], how="anti")
            .join(before.select("m", "r", "i").unique(), on=["m", "r", "i"], how="semi")
            .group_by("u", "a")
            .agg(C("i").unique())
        )
        labels = {(u, a): set(v) for u, a, v in truth.iter_rows()}
        pred = model.predict_proba(x.select(FIELDS).to_numpy(), thread_count=4)[:, 1]
        grouped = (
            x.with_columns(pred=pl.Series(pred))
            .sort(
                ["user", "anchor", "pred", "item"],
                descending=[False, False, True, False],
            )
            .group_by("user", "anchor")
            .agg(C("item"), C("label").sum())
        )
        for u, a, items, hit in grouped.iter_rows():
            y = labels[u, a]
            assert len(y.intersection(items)) == hit
            pairs += len(y)
            queries += 1
            scores += score(items, y)
    assert (pairs, queries) == (totals["pairs"], totals["positive"]), (
        pairs,
        queries,
        totals["pairs"],
        totals["positive"],
    )
    metrics = dict(zip(NAMES, (scores / queries).tolist()))
    metrics.update(
        {k + "_all": float(v / totals["requests"]) for k, v in zip(NAMES, scores)}
    )
    metrics["seconds"] = time.monotonic() - start
    return metrics
