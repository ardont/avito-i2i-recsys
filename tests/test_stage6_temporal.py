import unittest
import polars as pl
from src.retrieval.temporal_contact import build_temporal_contact_graph
from src.validation import DAY


class TestTemporalContactGraph(unittest.TestCase):
    def _sample_events(self, future_msg_item_after_t: int):
        # Evaluate at t_eval = 0. Cutoff C = -DAY guarantees C + DAY <= t_eval.
        # Events after t_eval (e.g. t = +100) MUST NOT leak into the graph!
        c = -DAY
        rows = [
            # Buyer 10 views seed 1 in [C-6h, C), views it twice, favs it, then contacts item 2 in [C, C+24h)
            (10, c - 1000, 0, 1, 1),
            (10, c - 900, 0, 1, 1),
            (10, c - 800, 1, 1, 1),
            (10, c + 3600, 2, 2, 1),
            # Buyer 11 views seed 1 before C and NEVER contacts anyone (still counted in src_obs!)
            (11, c - 500, 0, 1, 1),
            # Buyer 12 already contacted item 3 BEFORE C -> excluded if contacting again at c + 100
            (12, c - 2000, 2, 3, 1),
            (12, c - 400, 0, 1, 1),
            (12, c + 100, 2, 3, 1),
            # Event strictly AFTER t_eval (must never appear when evaluating at t_eval=0!)
            (13, 100, 0, 1, 1),
            (13, 200, 2, future_msg_item_after_t, 1),
        ]
        return pl.DataFrame(
            rows,
            schema=dict(u=pl.Int32, t=pl.Int32, e=pl.Int8, i=pl.Int32, l=pl.Int32),
            orient="row",
        )

    def test_cutoff_guard_blocks_leakage(self):
        h = self._sample_events(99)
        with self.assertRaises(ValueError):
            # Cutoff -100 + DAY > 0 must raise!
            build_temporal_contact_graph(h, {1}, t_eval=0, cutoffs=[-100])

    def test_future_events_and_prior_contacts_isolated(self):
        g_a = build_temporal_contact_graph(self._sample_events(88), {1}, t_eval=0, cutoffs=[-DAY])
        g_b = build_temporal_contact_graph(self._sample_events(99), {1}, t_eval=0, cutoffs=[-DAY])
        self.assertEqual(g_a, g_b)
        # Item 2 contacted validly -> present in all 4 channels (anchor, hist, fav, repeated)
        for ch in ("anchor2msg", "hist2msg", "fav2msg", "rep2msg"):
            self.assertIn(2, g_a[ch][1])
            self.assertNotIn(3, g_a[ch][1])  # Prior contact before C must be excluded
            self.assertNotIn(88, g_a[ch][1])  # Post-t_eval message must never leak
        # Denominator src_obs for anchor2msg includes buyer 10, buyer 11, buyer 12 (=3 exposures)
        self.assertEqual(g_a["anchor2msg"][1][2]["src_obs"], 3.0)
        self.assertEqual(g_a["anchor2msg"][1][2]["buyers"], 1.0)
        self.assertAlmostEqual(g_a["anchor2msg"][1][2]["cond_prob"], 1.0 / 3.0, places=5)

    def test_hyperactive_user_deduplicated(self):
        c = -DAY
        # Buyer 10 views seed 1 five times and messages item 2 three times -> counts as 1 buyer, 1 contact!
        rows = [
            (10, c - 1000, 0, 1, 1),
            (10, c - 900, 0, 1, 1),
            (10, c - 800, 0, 1, 1),
            (10, c + 100, 2, 2, 1),
            (10, c + 200, 2, 2, 1),
            (10, c + 300, 2, 2, 1),
        ]
        h = pl.DataFrame(rows, schema=dict(u=pl.Int32, t=pl.Int32, e=pl.Int8, i=pl.Int32, l=pl.Int32), orient="row")
        g = build_temporal_contact_graph(h, {1}, t_eval=0, cutoffs=[c])
        self.assertEqual(g["hist2msg"][1][2]["count"], 1.0)
        self.assertEqual(g["hist2msg"][1][2]["buyers"], 1.0)
