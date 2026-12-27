import unittest
import numpy as np
from .transfer_extract import crop, start, grouped
from .transfer_fetch import priority


class PanelTests(unittest.TestCase):
    def test_window(self):
        self.assertEqual(start(100), 38)
        self.assertEqual(start(5), 0)
        a = np.zeros((131, 134, 3), dtype=np.uint8)
        a[1,3] = [33, 8, 4]
        b = crop(a)
        self.assertEqual(b.shape, (128, 128, 3))
        self.assertEqual(b[0,0].tolist(), [4,8,33])

    def test_group_order(self):
        rows = [dict(key=k,hash=k) for k in sorted(map(str, range(128)),key=priority)]
        self.assertEqual(len(grouped(rows)),64)
        with self.assertRaises(ValueError):
            grouped(rows[::-1])
