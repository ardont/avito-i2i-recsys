import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path
import polars as pl
import pipeline as p
from pipeline import segment, fold, select_graph_seeds, select_winner, complete, cache_signature, save


def _build_batch_fixture():
    # User 8 recent interactions before t=0: anchor=1, blocked=2, inactive=99, valid recent=[3,4,5,6]
    # Item 6 is outside raw[:5] due to anchor+blocked+inactive -> legacy raw[:5] misses item 6!
    rows = [
        (8, -100, 0, 6, 1),
        (8, -90, 0, 5, 1),
        (8, -80, 0, 4, 1),
        (8, -70, 0, 99, 1),
        (8, -60, 0, 3, 1),
        (8, -50, 0, 2, 1),
        (8, -10, 0, 1, 1),
        (10, -200, 0, 6, 1),
        (10, -190, 1, 7, 1),
        (10, -180, 2, 7, 1),
        (11, -200, 0, 6, 1),
        (11, -190, 1, 7, 1),
        (12, -210, 0, 3, 1),
        (12, -200, 0, 8, 1),
        (20, -40, 0, 6, 1),
        (20, -35, 0, 9, 1),
    ]
    h = pl.DataFrame(
        rows,
        schema=dict(u=pl.Int32, t=pl.Int32, e=pl.Int8, i=pl.Int32, l=pl.Int32),
        orient="row",
    )
    cat = pl.DataFrame(
        [(i, 1) for i in [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]],
        schema=dict(i=pl.Int32, l=pl.Int32),
        orient="row",
    )
    blocked = {8: {2}}
    return h, cat, blocked


class Check(unittest.TestCase):
    def test_isolation(self):
        def simulate(target):
            h = pl.DataFrame(
                [
                    (8, -100, 0, 1, 1),
                    (8, -90, 0, 2, 1),
                    (8, -70, 1, 2, 1),
                    (8, -50, 0, 3, 1),
                    (8, -10, 2, target, 1),
                    (9, -83, 0, 1, 1),
                    (9, -79, 2, 3, 1),
                ],
                schema=dict(u=pl.Int32, t=pl.Int32, e=pl.Int8, i=pl.Int32, l=pl.Int32),
                orient="row",
            )
            past, cat, q, future = fold(h, -20, 8)
            self.assertEqual(len(future), 1)
            state = dict(rows=[], models={}, stats=Counter(), train=0, infer=0, choice="mix")
            feats = []
            segment(past, cat, q, {8: {target}}, {}, -20, "dev", state, feats)
            self.assertEqual(state["stats"]["pairs"], 2)
            return [x for x in feats if x[1] == 1]

        a, b = map(simulate, [2, 3])
        self.assertTrue(a)
        self.assertEqual([x[:3] + x[4:] for x in a], [x[:3] + x[4:] for x in b])

    def test_strict_fill_preserves_personal_order(self):
        h = pl.DataFrame(
            [
                (8, -100, 0, 1, 1),
                (8, -90, 0, 2, 1),
                (8, -70, 1, 2, 1),
                (9, -95, 0, 1, 1),
                (9, -85, 0, 4, 1),
                (9, -80, 0, 5, 1),
            ],
            schema=dict(u=pl.Int32, t=pl.Int32, e=pl.Int8, i=pl.Int32, l=pl.Int32),
            orient="row",
        )
        past, cat, q, _ = fold(h, -20, 8)
        state_inf = dict(rows=[], models={}, stats=Counter(), train=0, infer=0, choice="strict_fill")
        q1 = q.filter(pl.col("a") == 1).with_columns(pl.lit("r1").alias("request_id"))
        segment(past, cat, q1, {}, {}, 0, "final", state_inf, [])
        chosen = list(map(int, state_inf["rows"][0][1].split()))
        self.assertEqual(chosen[0], 2)
        self.assertTrue({4, 5}.issubset(set(chosen)))

    def test_seeds_cover_filtered_history_with_blocked_and_inactive(self):
        h, cat, blocked = _build_batch_fixture()
        q1 = pl.DataFrame(
            [("r_8_1", 8, 1, -10)],
            schema=dict(request_id=pl.String, u=pl.Int32, a=pl.Int32, at=pl.Int32),
            orient="row",
        )
        from src.retrieval import personal

        pers = personal(h, q1["u"].unique(), 0)
        pool = set(cat["i"])
        seeds = select_graph_seeds(q1, pers, pool, blocked, "final")
        self.assertEqual(seeds, {1, 3, 4, 5, 6})

    def test_batch_invariance_size_and_order(self):
        h, cat, blocked = _build_batch_fixture()
        q_single = pl.DataFrame(
            [("r_8_1", 8, 1, -10)],
            schema=dict(request_id=pl.String, u=pl.Int32, a=pl.Int32, at=pl.Int32),
            orient="row",
        )
        q_large = pl.DataFrame(
            [
                ("r_8_1", 8, 1, -10),
                ("r_20_6", 20, 6, -40),
                ("r_10_6", 10, 6, -200),
                ("r_12_3", 12, 3, -210),
            ],
            schema=dict(request_id=pl.String, u=pl.Int32, a=pl.Int32, at=pl.Int32),
            orient="row",
        )
        q_reversed = q_large.reverse()

        def run_seg(q):
            st = dict(rows=[], models={}, stats=Counter(), train=0, infer=0, choice="strict_fill")
            segment(h, cat, q, {}, blocked, 0, "final", st, [])
            return dict(st["rows"])["r_8_1"]

        pred_single = run_seg(q_single)
        pred_large = run_seg(q_large)
        pred_rev = run_seg(q_reversed)
        self.assertEqual(pred_single, pred_large)
        self.assertEqual(pred_single, pred_rev)
        self.assertIn("7", pred_single.split())

    def test_independent_requests_vs_requests_extra_match(self):
        with tempfile.TemporaryDirectory() as td:
            work = Path(td)
            repo_root = Path(__file__).resolve().parent.parent
            for name in ["src", "configs"]:
                shutil.copytree(repo_root / name, work / name)
            for name in ["pipeline.py", "run.py", "rank.py", "check.py", "STATUS.json"]:
                shutil.copyfile(repo_root / name, work / name)
            (work / "reports").mkdir()
            save(work / "reports/selection.json", dict(winner="strict_fill"))
            cfg_p = work / "configs/run.json"
            conf = json.loads(cfg_p.read_text())
            conf["buckets"] = 1
            cfg_p.write_text(json.dumps(conf))

            h, _, _ = _build_batch_fixture()
            data = work / "bootcamp_w1_2027/data"
            data.mkdir(parents=True)
            hist_rows = []
            for u, t_s, e, i, l in h.iter_rows():
                ev = {0: "view", 1: "favorite", 2: "first_text_message"}[e]
                hist_rows.append((u, i, ev, t_s * 1_000_000, 1, l, 1))
            hist_rows.append((8, 2, "first_text_message", -45 * 1_000_000, 1, 1, 1))
            pl.DataFrame(
                hist_rows,
                orient="row",
                schema=["user_id", "item_id", "event_type", "event_time_offset_us", "microcat_id", "location_id", "region_id"],
            ).with_columns(pl.col("user_id", "item_id", "microcat_id", "location_id", "region_id").cast(pl.Int32)).write_parquet(data / "history.parquet")
            pl.DataFrame(
                [(i, 1, 1, 1) for i in [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]],
                orient="row",
                schema=["item_id", "microcat_id", "location_id", "region_id"],
            ).with_columns(pl.col("item_id", "microcat_id", "location_id", "region_id").cast(pl.Int32)).write_parquet(data / "catalog.parquet")

            pl.DataFrame(
                {"request_id": ["r_8_1"], "user_id": [8], "anchor_item_id": [1], "anchor_view_offset_us": [-10_000_000]}
            ).with_columns(pl.col("user_id", "anchor_item_id").cast(pl.Int32)).write_parquet(data / "requests.parquet")
            pl.DataFrame(
                {"request_id": ["r_8_1", "r_20_6"], "user_id": [8, 20], "anchor_item_id": [1, 6], "anchor_view_offset_us": [-10_000_000, -40_000_000]}
            ).with_columns(pl.col("user_id", "anchor_item_id").cast(pl.Int32)).write_parquet(data / "requests_extra.parquet")

            subprocess.run([sys.executable, "run.py", "preview", "--choice", "strict_fill"], cwd=work, check=True)
            csv_small = (work / "submission/answer.csv").read_text(encoding="utf-8")
            subprocess.run([sys.executable, "run.py", "predict", "--choice", "strict_fill"], cwd=work, check=True)
            csv_from_extra = (work / "submission/answer.csv").read_text(encoding="utf-8")
            self.assertEqual(csv_small, csv_from_extra)

    def test_selection_considers_strict_fill(self):
        dev_res = [
            {"model_id": "B4", "ndcg10": 0.1585},
            {"model_id": "personal_multi", "ndcg10": 0.1563},
            {"model_id": "strict_fill", "ndcg10": 0.1632},
        ]
        self.assertEqual(select_winner(dev_res, {"ndcg10": 0.1552}), "strict_fill")
        self.assertEqual(select_winner(dev_res, {"ndcg10": 0.1700}), "cat")

    def test_cache_invalidation_on_meta_mismatch(self):
        with tempfile.TemporaryDirectory() as td:
            old_cache, old_report = p.CACHE, p.report
            try:
                p.CACHE = Path(td) / "artifacts"
                p.report = Path(td) / "reports"
                p.report.mkdir()
                root = p.CACHE / "dev3_B4"
                root.mkdir(parents=True)
                for b in range(p.cfg["buckets"]):
                    (root / f"{b}.json").write_text("{}")
                (p.report / "dev3.json").write_text("{}")
                sig = cache_signature("dev", 3, "B4")
                save(root / "cache_meta.json", sig)
                self.assertTrue(complete("dev", 3, "B4"))
                sig["config_hash"] = "stale"
                save(root / "cache_meta.json", sig)
                self.assertFalse(complete("dev", 3, "B4"))
            finally:
                p.CACHE, p.report = old_cache, old_report
