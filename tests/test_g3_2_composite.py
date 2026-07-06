import unittest

import torch

from run_g3_2_composite import largest_cc, dilate, compose, mask_iou


class G32MaskTests(unittest.TestCase):
    def test_largest_cc_empty_is_empty(self):
        m = torch.zeros(3, 1, 20, 20)
        self.assertEqual(float(largest_cc(m).sum()), 0.0)

    def test_largest_cc_full_is_full(self):
        # a single fully-connected component survives unchanged
        m = torch.ones(2, 1, 16, 16)
        self.assertTrue(torch.equal(largest_cc(m), m))

    def test_largest_cc_keeps_only_larger_blob(self):
        m = torch.zeros(1, 1, 20, 20)
        m[0, 0, 1:4, 1:4] = 1.0     # small blob = 9 px
        m[0, 0, 8:16, 8:16] = 1.0   # large blob = 64 px
        out = largest_cc(m)
        self.assertEqual(float(out.sum()), 64.0)               # only the large blob
        self.assertEqual(float(out[0, 0, 1:4, 1:4].sum()), 0.0)  # small blob dropped
        self.assertEqual(float(out[0, 0, 8:16, 8:16].sum()), 64.0)

    def test_dilate_grows_and_is_idempotent_on_full(self):
        m = torch.zeros(1, 1, 21, 21)
        m[0, 0, 10, 10] = 1.0
        d = dilate(m, 15)
        self.assertEqual(float(d.sum()), 15 * 15)              # 15x15 square around the point
        full = torch.ones(1, 1, 21, 21)
        self.assertTrue(torch.equal(dilate(full, 15), full))    # full stays full
        self.assertRaises(ValueError, dilate, m, 14)            # even kernel rejected

    def test_compose_degenerate_masks(self):
        src = torch.rand(4, 3, 8, 8)
        g1 = torch.rand(4, 3, 8, 8)
        zero = torch.zeros(4, 1, 8, 8)
        one = torch.ones(4, 1, 8, 8)
        self.assertTrue(torch.equal(compose(src, g1, zero), src))  # empty mask -> source
        self.assertTrue(torch.equal(compose(src, g1, one), g1))    # full mask  -> up(G1)

    def test_mask_iou(self):
        a = torch.zeros(2, 1, 10, 10)
        b = torch.zeros(2, 1, 10, 10)
        a[0, 0, :5] = 1.0            # 50 px
        b[0, 0, :5] = 1.0            # identical -> IoU 1
        a[1, 0, :6] = 1.0            # 60 px
        b[1, 0, 3:9] = 1.0           # 60 px, overlap rows 3..5 = 30, union = 90 -> 1/3
        iou = mask_iou(a, b)
        self.assertAlmostEqual(float(iou[0]), 1.0, places=5)
        self.assertAlmostEqual(float(iou[1]), 30.0 / 90.0, places=5)
        # disjoint -> 0
        c = torch.zeros(1, 1, 4, 4); d = torch.zeros(1, 1, 4, 4)
        c[0, 0, 0] = 1.0; d[0, 0, 3] = 1.0
        self.assertEqual(float(mask_iou(c, d)[0]), 0.0)


if __name__ == "__main__":
    unittest.main()
