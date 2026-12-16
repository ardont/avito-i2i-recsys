import json
import pathlib
import tempfile
import unittest
from unittest.mock import patch

import polars as pl
from src.validation import DAY
import research.stage6_pipeline as sp


class TestStage6Pipeline(unittest.TestCase):
    def _build_synthetic_bucket(self, base: pathlib.Path, future_item_after_t: int):
        b0 = base / "sub4" / "hist" / "b=0"
        b0.mkdir(parents=True, exist_ok=True)
        # Eval at t_eval = -3*DAY, cutoffs [-21..-4]*DAY.
        t_eval = -3 * DAY
        c = -4 * DAY
        rows = [
            # m=1, r=1 segment: 25 buyers so pool has >10 items & positive query at t_eval
            *[(100 + k, c - 3600, 0, 1 + (k % 12), 1) for k in range(25)],
            *[(100 + k, c + 3600, 2, 2 + (k % 12), 1) for k in range(25)],
            # Anchor buyer u=8 (8 % 8 == 0): views item 1 at [t_eval-3600, t_eval) and messages item 2 in [t_eval, t_eval+DAY)
            (8, t_eval - 7200, 0, 3, 1),
            (8, t_eval - 1800, 0, 1, 1),
            (8, t_eval + 1800, 2, 2, 1),
            # Post-(t_eval + DAY) event that must never leak into fold features
            (8, t_eval + 2 * DAY, 2, future_item_after_t, 1),
        ]
        df = pl.DataFrame(
            [(1, 1, *r) for r in rows],
            schema=dict(m=pl.Int32, r=pl.Int32, u=pl.Int32, t=pl.Int32, e=pl.Int8, i=pl.Int32, l=pl.Int32),
            orient="row",
        )
        df.write_parquet(b0 / "seg.parquet")
        msgs = pl.DataFrame([(999, -20 * DAY, 999)], schema=dict(u=pl.Int32, first_t=pl.Int32, i=pl.Int32), orient="row")
        msgs.write_parquet(base / "sub4" / "messages.parquet")

    def test_extract_resume_and_temporal_isolation(self):
        with tempfile.TemporaryDirectory() as td1, tempfile.TemporaryDirectory() as td2:
            b1, b2 = pathlib.Path(td1), pathlib.Path(td2)
            self._build_synthetic_bucket(b1, 777)
            self._build_synthetic_bucket(b2, 888)

            orig_art = sp.ART_ROOT
            orig_rep = sp.REPORTS_ROOT
            orig_src = sp._get_source_paths
            try:
                sp.ART_ROOT = b1 / "art"
                sp.REPORTS_ROOT = b1 / "rep"
                sp._get_source_paths = lambda src: (b1 / "sub4" / "messages.parquet", [b1 / "sub4" / "hist" / "b=0"])
                f1 = sp.extract_fold(3, 8, "eval", source="sub4", resume=True)
                self.assertTrue((f1 / "fold_done.json").exists())
                # Second call must hit resume shortcut cleanly
                f1_resumed = sp.extract_fold(3, 8, "eval", source="sub4", resume=True)
                self.assertEqual(f1, f1_resumed)

                # Extract & train LogReg on -5d synthetic fold -> eval -3d
                sp.extract_fold(4, 4, "train", source="sub4", resume=True)
                mpath = sp.train_model("logreg", [4], source="sub4", dev_mod=4, seed=42)
                self.assertTrue(mpath.exists())
                rpath = sp.eval_model("logreg_sub4_f4_m4_s42", 3, source="sub4", dev_mod=8)
                res = json.loads(rpath.read_text(encoding="utf-8"))
                self.assertIn("pos_queries", res)
                self.assertIn("all_queries", res)

                # Check future isolation: post-window target 777 vs 888 yields identical extracted features!
                q1 = pl.read_parquet(f1 / "feat_b0.parquet")
                sp.ART_ROOT = b2 / "art"
                sp._get_source_paths = lambda src: (b2 / "sub4" / "messages.parquet", [b2 / "sub4" / "hist" / "b=0"])
                f2 = sp.extract_fold(3, 8, "eval", source="sub4", resume=False)
                q2 = pl.read_parquet(f2 / "feat_b0.parquet")
                self.assertTrue(q1.equals(q2))
            finally:
                sp.ART_ROOT = orig_art
                sp.REPORTS_ROOT = orig_rep
                sp._get_source_paths = orig_src


if __name__ == "__main__":
    unittest.main()
