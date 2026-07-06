"""Grid layout helpers for the G1 gutter-freeze probe (plan §3k).

A gutter grid tiles the views with thin borders (an outer frame + internal separators).
Freezing those gutter pixels to the source via RePaint makes a re-tiling of the grid
structurally impossible: the separators cannot move, so the cell count cannot change.
The mask builder here is pipeline-agnostic and unit-tested; ``run_script`` packs the
mask + the source latent into the ``repaint`` dict consumed by ``FlowEditFLUX``.
"""

from __future__ import annotations

import torch


def gutter_bands(num_cells: int, cell: int, gutter: int) -> list[tuple[int, int]]:
    """Half-open ``[start, end)`` gutter bands along one axis, with an outer frame.

    Layout: ``gutter, cell, gutter, cell, …, cell, gutter`` — ``num_cells+1`` bands.
    """
    bands = []
    p = 0
    bands.append((p, p + gutter))
    p += gutter
    for _ in range(num_cells):
        p += cell
        bands.append((p, p + gutter))
        p += gutter
    return bands


def build_gutter_mask(
    rows: int,
    cols: int,
    cell_h: int,
    cell_w: int,
    gutter: int,
    height: int,
    width: int,
) -> torch.Tensor:
    """Binary ``[1, 1, height, width]`` mask: 1 on every gutter pixel (frame + separators).

    All dimensions are in the same units (use latent-resolution values to build the
    latent-space mask). The band layout must exactly tile the axis:
    ``(num_cells+1)*gutter + num_cells*cell == length``.
    """
    if (rows + 1) * gutter + rows * cell_h != height:
        raise ValueError(f"row layout {(rows + 1)}*{gutter}+{rows}*{cell_h} != {height}")
    if (cols + 1) * gutter + cols * cell_w != width:
        raise ValueError(f"col layout {(cols + 1)}*{gutter}+{cols}*{cell_w} != {width}")
    mask = torch.zeros(1, 1, height, width)
    for start, end in gutter_bands(rows, cell_h, gutter):
        mask[:, :, start:end, :] = 1.0
    for start, end in gutter_bands(cols, cell_w, gutter):
        mask[:, :, :, start:end] = 1.0
    return mask
