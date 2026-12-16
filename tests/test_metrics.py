import unittest
from src.metrics import score, IDEAL


class Metrics(unittest.TestCase):
    def test_missing(self):
        s = score([7, 3], {3, 5})
        self.assertAlmostEqual(s[0], (IDEAL[2] - 1) / IDEAL[2])
        self.assertAlmostEqual(s[1], 1 / IDEAL[2])
        self.assertEqual(s[7], 0.5)

    def test_boundaries(self):
        s = score(list(range(101)), {10, 99, 100})
        self.assertEqual(s[0], 0)
        self.assertAlmostEqual(s[7], 2 / 3)
        self.assertAlmostEqual(s[1], IDEAL[2] / IDEAL[3])
        self.assertEqual(s[8], 1)

    def test_empty(self):
        self.assertEqual(sum(score([], set())), 0)
        self.assertEqual(score([1], set())[3], 1)
        self.assertAlmostEqual(score(list(range(12)), set(range(12)))[0], 1)
