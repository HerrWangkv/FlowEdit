import tempfile
import unittest

import torch
from PIL import Image

from evaluate_g0 import crops_from_gutter_grid, GUT, GUT_CELL_W, GUT_CELL_H
from run_g3_composite import build_composite, repaint_pin


def _make_gutter_grid():
    """Synthetic 1552x1168 gutter grid: cell i filled with a distinct constant colour,
    gutters white -- so a correctly aligned crop returns a uniform cell colour."""
    W = (3 + 1) * GUT + 3 * GUT_CELL_W
    H = (3 + 1) * GUT + 3 * GUT_CELL_H
    grid = Image.new("RGB", (W, H), "white")
    for i in range(9):
        r, c = i // 3, i % 3
        x = GUT + c * (GUT_CELL_W + GUT)
        y = GUT + r * (GUT_CELL_H + GUT)
        color = (10 + 20 * i, 5 * i, 255 - 20 * i)
        grid.paste(Image.new("RGB", (GUT_CELL_W, GUT_CELL_H), color), (x, y))
    return grid


class G3CompositeTests(unittest.TestCase):
    def test_gutter_crop_alignment(self):
        # each crop must land on its cell (uniform colour), never on a gutter.
        with tempfile.NamedTemporaryFile(suffix=".png") as tmp:
            _make_gutter_grid().save(tmp.name)
            crops = crops_from_gutter_grid(tmp.name)
            self.assertEqual(len(crops), 9)
            for i, cr in enumerate(crops):
                self.assertEqual(cr.size, (GUT_CELL_W, GUT_CELL_H))
                px = torch.tensor(list(cr.getdata()), dtype=torch.float32)
                self.assertEqual(px.std(dim=0).sum().item(), 0.0)  # uniform => aligned
                self.assertEqual(tuple(int(v) for v in px[0].tolist()), (10 + 20 * i, 5 * i, 255 - 20 * i))

    def test_zero_mask_composite_is_source(self):
        # if G1 == source, edit_masks is all-zero => composite is exactly the source.
        device = torch.device("cpu")
        src = [Image.new("RGB", (992, 736), (100, 120, 140)) for _ in range(9)]
        # a "G1 grid" whose cells equal the source colour -> zero difference
        W = (3 + 1) * GUT + 3 * GUT_CELL_W
        H = (3 + 1) * GUT + 3 * GUT_CELL_H
        g1 = Image.new("RGB", (W, H), (100, 120, 140))
        with tempfile.NamedTemporaryFile(suffix=".png") as tmp:
            g1.save(tmp.name)
            composite, mask, _up, fracs = build_composite(src, tmp.name, device)
        self.assertEqual(float(mask.sum()), 0.0)
        self.assertTrue(all(f == 0.0 for f in fracs))
        for s, c in zip(src, composite):
            self.assertTrue(torch.equal(
                torch.tensor(list(s.getdata())), torch.tensor(list(c.getdata()))))

    def test_repaint_background_bit_exact(self):
        # bg_keep==1 -> exactly reference; bg_keep==0 -> exactly x (no-op on FG).
        x = torch.randn(9, 48, 64)
        ref = torch.randn(9, 48, 64)
        bg = torch.zeros(9, 48, 64)
        bg[:, :24] = 1.0  # half background, half foreground
        out = repaint_pin(x, ref, bg)
        self.assertTrue(torch.equal(out[:, :24], ref[:, :24]))   # background bit-exact ref
        self.assertTrue(torch.equal(out[:, 24:], x[:, 24:]))     # foreground untouched
        # all-zero bg_keep is an exact no-op
        self.assertTrue(torch.equal(repaint_pin(x, ref, torch.zeros_like(bg)), x))


if __name__ == "__main__":
    unittest.main()
