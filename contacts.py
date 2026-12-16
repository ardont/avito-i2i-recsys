"""Measure prior signals for last-day contacts, independent of the test cohort."""

from eda import DAY, T, PAIR, batches, pl, Path, json


def research():
    target = pl.concat(
        [
            b.filter(
                (pl.col(T) >= -DAY) & (pl.col("event_type") == "first_text_message")
            ).select(PAIR)
            for b in batches("history")
        ]
    ).unique()
    past = pl.concat(
        [
            b.filter(pl.col(T) < -DAY)
            .join(target, on=PAIR, how="semi")
            .select(*PAIR, T, "event_type")
            for b in batches("history")
        ]
    )
    stats = past.group_by(PAIR).agg(
        (pl.col("event_type") == "view").sum().alias("views"),
        (pl.col("event_type") == "favorite").any().alias("fav"),
        (pl.col("event_type") == "first_text_message").any().alias("contact"),
        pl.col(T).filter(pl.col("event_type") == "view").max().alias("last_view"),
    )
    x = target.join(stats, on=PAIR, how="left")
    metrics = dict(
        pairs=len(x),
        seen=int((x["views"] > 0).sum()),
        repeated=int((x["views"] > 1).sum()),
        fav=int(x["fav"].sum()),
        prior_contact=int(x["contact"].sum()),
        recent6h=int((x["last_view"] >= -DAY - DAY // 4).sum()),
    )
    Path("reports").mkdir(exist_ok=True)
    Path("reports/contacts.json").write_text(json.dumps(metrics, indent=2))
    print(metrics)


if __name__ == "__main__":
    research()
