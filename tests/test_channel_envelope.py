import unittest
import numpy as np
from channel_envelope import SHAPE, QPS, checked_matrix, decisions
from angular_check import bound


class ChannelTests(unittest.TestCase):
    def test_single_channel_and_union(self):
        banks = {}
        for q in QPS:
            a = np.zeros(SHAPE)
            a[..., 0] = .7
            a[..., 1] = .9
            a[..., 25] = .7 if q == "38" else .1
            banks[q] = checked_matrix(a, np.ones(SHAPE, dtype=bool))
        t, merged = decisions(banks)
        self.assertTrue(np.all(t == .7))
        self.assertTrue(banks["32"]["alert"][..., 0].all())
        self.assertFalse(merged["32"]["alert"][..., 0].any())
        self.assertTrue(merged["32"]["alert"][..., 1].all())

    def test_exact_direction(self):
        r = bound(1., 1., 1., 1., 1., 1., 0., True, .8)
        self.assertEqual(r["sphere_lower"], 1.)
        self.assertTrue(r["sphere_sufficient"])
