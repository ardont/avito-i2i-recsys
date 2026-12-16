"""Segment-level retrieval. No dense request x catalog arrays."""

from collections import defaultdict
from math import log1p
import polars as pl
from src.validation import C, DAY


def popularity(h, cat, t):
    age = t - C("t")
    m = C("e") == 2
    v = C("e") == 0
    f = C("e") == 1
    stats = h.group_by("i").agg(
        C("u").n_unique().alias("buyers"),
        C("u").filter(m).n_unique().alias("writers"),
        ((-age / 86400).exp() * m).sum().alias("msg"),
        *[
            (v & (age <= w)).sum().alias("v" + str(w))
            for w in [21600, DAY, 3 * DAY, 7 * DAY]
        ],
        ((-age / 172800).exp() * (1 + 4 * f.cast(pl.Int32) + 10 * m.cast(pl.Int32)))
        .sum()
        .alias("trend"),
    )
    return (
        cat.join(stats, on="i", how="left")
        .fill_null(0)
        .with_columns(rate=(C("writers") + 1) / (C("buyers") + 40))
        .with_columns(pop=C("trend") * (0.5 + C("rate") * 20))
        .sort(["pop", "i"], descending=[True, False])
    )


def personal(h, users, t):
    x = h.filter((C("e") != 2) & C("u").is_in(users.implode()))
    v = C("e") == 0
    f = C("e") == 1
    g = x.group_by("u", "i").agg(
        C("t").max(),
        v.sum().alias("views"),
        f.sum().alias("favs"),
        C("t").filter(v).min().alias("first"),
        C("t").filter(v).max().alias("last"),
        C("t").filter(f).max().alias("favtime"),
        (C("t") // DAY).n_unique().alias("days"),
        *[
            (v & (C("t") >= t - w)).sum().alias("v" + str(w))
            for w in [3600, 21600, DAY, 7 * DAY]
        ],
    )
    people = defaultdict(list)
    for row in g.sort(["t", "i"], descending=[True, False]).iter_rows(named=True):
        people[row.pop("u")].append(row)
    return people


def graph(h, seeds, t, cat, k=100, days=14):
    # First six following events only, then collapse repeated evidence per user.
    if not seeds or h.height < 2:
        return {}, {}, {}
    x = (
        h.filter(C("t") >= t - days * DAY)
        .select("u", "i", "t", "e")
        .sort(["u", "t", "i", "e"])
        .with_columns(
            seed=C("i").is_in(pl.Series(list(seeds), dtype=pl.Int32).implode())
        )
    )
    pieces = []
    for step in range(1, 7):
        a = x.slice(0, max(0, len(x) - step))
        b = x.slice(step)
        pairs = a.hstack(b.rename({c: c + "2" for c in b.columns})).filter(
            (C("u") == C("u2"))
            & (C("i") != C("i2"))
            & ((C("t2") - C("t")) <= DAY)
            & (C("seed") | C("seed2"))
        )
        for rev in [False, True]:
            s, d = ("2", "") if rev else ("", "2")
            y = pairs.filter(C("seed" + s) & (C("e" + s) < 2))
            if y.is_empty():
                continue
            dt = C("t2") - C("t")
            weight = ((-dt / 7200).exp() + 0.08) * ((C("t2") - t) / (7 * DAY)).exp()
            pieces.append(
                y.select(
                    "u",
                    C("i" + s).alias("a"),
                    C("i" + d).alias("i"),
                    (weight * (1 + 2 * (C("e" + d) == 1).cast(pl.Int32))).alias("co"),
                    (
                        weight
                        * (1 + 2 * (C("e") == 1).cast(pl.Int32))
                        * (C("e2") == 2)
                        * (dt > 0)
                        * int(not rev)
                    ).alias("msg"),
                    (
                        weight
                        * (C("e2") == 1)
                        * (C("e") == 0)
                        * (dt > 0)
                        * int(not rev)
                    ).alias("fav"),
                )
            )
    if not pieces:
        return {}, {}, {}
    edges = (
        pl.concat(pieces)
        .group_by("a", "i", "u")
        .agg(C("co", "msg", "fav").max())
        .group_by("a", "i")
        .agg(C("co", "msg", "fav").sum(), pl.len().alias("n"))
        .join(cat.select("i", "buyers"), on="i")
    )
    del pieces
    out = []
    for name in ["co", "msg", "fav"]:
        scores = (
            edges.filter(C(name) > 0)
            .with_columns(
                score=C(name) * (C("n") / (C("n") + 2)) / (C("buyers") + 10).pow(0.45)
            )
            .sort(["a", "score", "i"], descending=[False, True, False])
            .group_by("a", maintain_order=True)
            .agg(C("i").head(k))
        )
        out.append(dict(scores.iter_rows()))
    return out


def fuse(parts, limit=500):
    scores = defaultdict(float)
    for items, w in parts:
        for j, i in enumerate(items):
            scores[i] += w / (10 + j)
    return sorted(scores, key=lambda i: (-scores[i], i))[:limit]


def multi(seeds, graphs):
    return fuse(
        [
            (g.get(i, [])[:40], w / (1 + j * 0.35))
            for j, i in enumerate(seeds)
            for g, w in zip(graphs, [1, 1.8, 0.7])
        ],
        150,
    )


def intent(row, t):
    return (1 + 0.45 * log1p(row["views"]) + 1.4 * bool(row["favs"])) / (
        1 + (t - row["t"]) / 3600
    ) ** 0.46
