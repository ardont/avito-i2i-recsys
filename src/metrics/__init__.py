from math import log2
from itertools import accumulate

D = [1 / log2(i + 2) for i in range(10)]
IDEAL = [0] + list(accumulate(D))
KS = (10, 20, 50, 100, 200, 500)
NAMES = ["ndcg10", "oracle_ndcg10", "hitrate10", "coverage"] + [
    f"recall{k}" for k in KS
]


def score(items, truth):
    if not truth:
        return [0.0, 0.0, 0.0, float(bool(items))] + [0.0] * len(KS)
    hits = [i for i, x in enumerate(items[:500]) if x in truth]
    norm = IDEAL[min(10, len(truth))]
    return [
        sum(D[i] for i in hits if i < 10) / norm,
        IDEAL[min(10, sum(i < 100 for i in hits))] / norm,
        float(bool(hits) and hits[0] < 10),
        float(bool(items)),
    ] + [sum(i < k for i in hits) / len(truth) for k in KS]
