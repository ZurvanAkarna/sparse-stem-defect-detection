"""Small regression checks. Run with python -m unittest."""

import unittest

import numpy as np

from adaptive import select_ef1
from audit_split import DEVELOPMENT
from evaluation import match
from graph import load_model
from inputs import HASHES, TRAIN, VALID
from sampling import FIELDS, RATES, TRIALS, observation


class TestBenchmark(unittest.TestCase):
    def test_splits(self):
        all_ids = TRAIN + VALID + DEVELOPMENT + FIELDS
        self.assertEqual(len(set(all_ids)), len(all_ids))
        self.assertEqual(len(TRIALS) * len(FIELDS), 260)
        for k in all_ids:
            for folder in ("image", "label"):
                self.assertIn(f"{folder}/{k}.png", HASHES)
        self.assertEqual(len({HASHES[f"image/{k}.png"] for k in all_ids}), len(all_ids))

    def test_assignment(self):
        # Greedy would consume the only feasible partner of the second site.
        e = match(
            np.array([[1.0, 0.0], [-3.0, 0.0]]), np.array([[0.0, 0.0], [4.0, 0.0]])
        )
        self.assertEqual(list(e.reference), [1, 0])
        self.assertEqual(list(e.status), ["TP", "TP"])

    def test_repeat(self):
        a = np.ones((1024, 1024))
        masks = [observation(a, 1, 0.25, r)[1].tobytes() for r in range(5)]
        self.assertEqual(len(set(masks)), 5)
        self.assertEqual(masks[2], observation(a, 1, 0.25, 2)[1].tobytes())

    def test_empty(self):
        e = match(np.empty((0, 2)), np.array([[1.0, 2.0]]))
        self.assertEqual(list(e.status), ["FN"])

    def test_nested_and_disjoint(self):
        a = np.ones((1024, 1024))
        previous = a.astype(bool)
        for f in RATES:
            obs, m, ch = observation(a, 24, f)
            np.testing.assert_array_equal(ch.sum(0), m)
            self.assertEqual(m.sum(), f * a.size)
            self.assertTrue(previous[m].all())
            self.assertTrue((obs[~m] == 0).all())
            previous = m

    def test_block_budget(self):
        for f in RATES:
            _, m, _ = observation(np.zeros((1024, 1024)), 24, f)
            counts = m.reshape(128, 8, 128, 8).sum((1, 3))
            self.assertTrue((counts == round(64 * f)).all())

    def test_decisions(self):
        self.assertFalse(select_ef1(np.ones(5)).any())
        self.assertFalse(select_ef1(np.array([np.nan])).any())
        np.testing.assert_array_equal(
            select_ef1(np.array([0.1, 0.55, 0.70, 0.9])), [True, True, False, False]
        )

    def test_matching(self):
        events = match(np.array([[0, 1], [0, 2]]), np.array([[0, 0], [10, 10]]))
        self.assertCountEqual(events.status, ["FP", "TP", "FN"])

    def test_checkpoints(self):
        for f in RATES:
            net, center, sd, cut = load_model(f)
            self.assertEqual(center.shape, (12,))
            self.assertTrue(np.all(sd > 0) and np.isfinite(cut) and not net.training)
