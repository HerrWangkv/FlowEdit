"""Stack source views (left) and edited views (right) into one comparison grid."""

from __future__ import annotations

import argparse
import glob
import math
from pathlib import Path

import yaml
from PIL import Image


def grid(images, cols, cell):
    rows = math.ceil(len(images) / cols)
    canvas = Image.new("RGB", (cols * cell[0], rows * cell[1]), "white")
    for index, image in enumerate(images):
        resized = image.convert("RGB").resize(cell)
        canvas.paste(resized, ((index % cols) * cell[0], (index // cols) * cell[1]))
    return canvas


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_yaml", default="mv_edits_bear.yaml")
    parser.add_argument("--exp_dir", required=True)
    parser.add_argument("--cols", type=int, default=3)
    parser.add_argument("--cell", type=int, nargs=2, default=(248, 184))
    args = parser.parse_args()

    with open(args.dataset_yaml) as file:
        data = yaml.load(file, Loader=yaml.FullLoader)[0]
    source_images = [Image.open(p).convert("RGB") for p in data["input_imgs"]]

    tar = sorted(glob.glob(str(Path(args.exp_dir) / "**" / "tar_0"), recursive=True))
    pngs = sorted(glob.glob(str(Path(tar[0]) / "output_*view*.png")))
    edited_images = [Image.open(p).convert("RGB") for p in pngs]

    cell = (int(args.cell[0]), int(args.cell[1]))
    source_grid = grid(source_images, args.cols, cell)
    edit_grid = grid(edited_images, args.cols, cell)
    combined = Image.new("RGB", (source_grid.width + edit_grid.width + 16, source_grid.height), "white")
    combined.paste(source_grid, (0, 0))
    combined.paste(edit_grid, (source_grid.width + 16, 0))
    out = Path(tar[0]) / "source_grid_left_edit_grid_right.jpg"
    combined.save(out, quality=95)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
