"""Stage 6A: Leakage-free Temporal Contact Graph (sparse, segment-level).

For a sequence of historical cutoffs C satisfying C + DAY <= t_eval:
- History features / source interactions are restricted strictly to [C - history_days * DAY, C)
- Target contacts (first_text_message, e == 2) are taken strictly from [C, C + DAY)
- Non-converting buyers (0 future contacts) are included in denominator src_obs
- Per-(cutoff, u, a, i) deduplication prevents hyper-active users from inflating edge weights
- Prior contacts (u, i with message before C) and self-links (a == i) are excluded
"""

from collections import defaultdict
import math
import polars as pl
from src.validation import C, DAY


def build_temporal_contact_graph(
    h: pl.DataFrame,
    seeds: set[int],
    t_eval: int,
    cutoffs: list[int],
    *,
    history_days: int = 14,
    alpha: float = 20.0,
    top_k: int = 200,
) -> dict[int, dict[str, dict[int, dict[str, float]]]]:
    """Build sparse 4-channel Temporal Contact Graph for seed items up to t_eval.

    Returns:
        channels[channel_name][seed_item][cand_item] = {
            "count": float, "buyers": float, "src_obs": float,
            "cond_prob": float, "smooth_prob": float, "lift": float,
            "fresh": float, "mean_dt_h": float,
        }
        where channel_name in ("anchor2msg", "hist2msg", "fav2msg", "rep2msg").
    """
    channel_names = ("anchor2msg", "hist2msg", "fav2msg", "rep2msg")
    empty = {ch: {} for ch in channel_names}
    if not seeds or not cutoffs or h.height < 2:
        return empty

    for c in cutoffs:
        if c + DAY > t_eval:
            raise ValueError(f"Temporal leakage violation: cutoff {c} + {DAY} > t_eval {t_eval}")

    seed_series = pl.Series(list(seeds), dtype=pl.Int32).implode()
    src_obs = {ch: defaultdict(int) for ch in channel_names}
    # Edge accumulators keyed by (ch, a, i)
    edge_cnt = {ch: defaultdict(int) for ch in channel_names}
    edge_buyers = {ch: defaultdict(set) for ch in channel_names}
    edge_fresh = {ch: defaultdict(float) for ch in channel_names}
    edge_dt_sum = {ch: defaultdict(float) for ch in channel_names}
    cand_msgs = defaultdict(int)
    total_exposures = 0

    # Global prior messages strictly before each cutoff c (derived only from h, t < c)
    for c in sorted(cutoffs):
        hist_win = h.filter((C("t") < c) & (C("t") >= c - history_days * DAY))
        if hist_win.is_empty():
            continue
        seed_hist = hist_win.filter((C("e") < 2) & C("i").is_in(seed_series))
        if seed_hist.is_empty():
            continue

        # Prior contacted (u, i) strictly before c
        prior_msg = (
            h.filter((C("t") < c) & (C("e") == 2))
            .select("u", "i")
            .unique()
        )
        # Future first messages inside [c, c + DAY)
        fut_msg = (
            h.filter((C("t") >= c) & (C("t") < c + DAY) & (C("e") == 2))
            .group_by("u", "i")
            .agg(C("t").min().alias("t_msg"))
        )
        if not prior_msg.is_empty() and not fut_msg.is_empty():
            fut_msg = fut_msg.join(prior_msg, on=["u", "i"], how="anti")

        # Per (u, a) summary strictly before c for the 4 source types
        ua_src = (
            seed_hist.group_by("u", C("i").alias("a"))
            .agg(
                C("t").max().alias("t_last"),
                (C("e") == 0).sum().alias("views"),
                (C("e") == 1).sum().alias("favs"),
                ((C("e") == 0) & (C("t") >= c - 21600)).max().alias("is_anchor6h"),
            )
        )
        if ua_src.is_empty():
            continue

        # Count all source exposures (including buyers with zero future contacts!)
        total_exposures += ua_src.height
        for a_id, is_anc, vs, fs in ua_src.select("a", "is_anchor6h", "views", "favs").iter_rows():
            src_obs["hist2msg"][a_id] += 1
            if is_anc:
                src_obs["anchor2msg"][a_id] += 1
            if fs > 0:
                src_obs["fav2msg"][a_id] += 1
            if vs >= 2:
                src_obs["rep2msg"][a_id] += 1

        if fut_msg.is_empty():
            continue

        for i_id, cnt_m in fut_msg.group_by("i").len().iter_rows():
            cand_msgs[i_id] += cnt_m

        # Join source (u, a) with buyer u's valid future targets i != a
        # Because ua_src is already grouped by (u, a) and fut_msg by (u, i), each (c, u, a, i) appears at most once!
        joined = ua_src.join(fut_msg, on="u", how="inner").filter(C("a") != C("i"))
        if joined.is_empty():
            continue

        rec_decay = math.exp((c - t_eval) / (7 * DAY))
        for u_id, a_id, t_last, vs, fs, is_anc, i_id, t_msg in joined.select(
            "u", "a", "t_last", "views", "favs", "is_anchor6h", "i", "t_msg"
        ).iter_rows():
            dt_h = max(0.0, (t_msg - t_last) / 3600.0)
            fresh_w = rec_decay * (math.exp(-dt_h / 12.0) + 0.1)
            active_chs = ["hist2msg"]
            if is_anc:
                active_chs.append("anchor2msg")
            if fs > 0:
                active_chs.append("fav2msg")
            if vs >= 2:
                active_chs.append("rep2msg")
            for ch in active_chs:
                key = (a_id, i_id)
                edge_cnt[ch][key] += 1
                edge_buyers[ch][key].add(u_id)
                edge_fresh[ch][key] += fresh_w
                edge_dt_sum[ch][key] += dt_h

    denom_global = max(1, total_exposures)
    base_p0 = 1.0 / max(100, denom_global)
    out = {ch: {} for ch in channel_names}
    for ch in channel_names:
        by_seed = defaultdict(list)
        for (a_id, i_id), cnt in edge_cnt[ch].items():
            n_obs = max(1, src_obs[ch][a_id])
            n_buy = len(edge_buyers[ch][(a_id, i_id)])
            p_cond = cnt / n_obs
            p_item = max(base_p0, cand_msgs.get(i_id, 1) / denom_global)
            p_smooth = (cnt + alpha * p_item) / (n_obs + alpha)
            lift = p_smooth / max(1e-7, p_item)
            fresh = edge_fresh[ch][(a_id, i_id)]
            mean_dt_h = edge_dt_sum[ch][(a_id, i_id)] / cnt
            # Ranking score emphasizes multi-buyer smoothed probability & lift
            score = p_smooth * math.log1p(n_buy) * min(20.0, max(0.5, math.log1p(lift))) * (0.5 + 0.5 * (fresh / cnt))
            by_seed[a_id].append((
                score,
                i_id,
                {
                    "count": float(cnt),
                    "buyers": float(n_buy),
                    "src_obs": float(n_obs),
                    "cond_prob": p_cond,
                    "smooth_prob": p_smooth,
                    "lift": lift,
                    "fresh": fresh,
                    "mean_dt_h": mean_dt_h,
                    "score": score,
                },
            ))
        for a_id, lst in by_seed.items():
            lst.sort(key=lambda z: (-z[0], z[1]))
            out[ch][a_id] = {it: feat for _, it, feat in lst[:top_k]}
    return out
