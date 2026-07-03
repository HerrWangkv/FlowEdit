"""Per-view CLIP-Dir of decoded intermediate views at a refresh/commitment checkpoint.

Measures how far each view has moved toward the target prompt at t_escape (the B2
"escape confirmation"; the same signal Stage C uses to pick a commitment point).
Reads the images dumped by the refresh closure into <exp>/refresh_decodes/.
"""

from __future__ import annotations

import argparse
import glob
from pathlib import Path

import torch
import yaml
from PIL import Image


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_yaml", default="mv_edits_bear.yaml")
    parser.add_argument("--decodes_dir", required=True, help="<exp>/refresh_decodes directory")
    parser.add_argument("--checkpoint", default="0.20", help="checkpoint prefix, e.g. 0.20")
    parser.add_argument("--device_number", type=int, default=0)
    parser.add_argument("--clip_model", default="openai/clip-vit-large-patch14")
    args = parser.parse_args()
    device = torch.device(f"cuda:{args.device_number}" if torch.cuda.is_available() else "cpu")

    with open(args.dataset_yaml) as file:
        data = yaml.load(file, Loader=yaml.FullLoader)[0]
    source_images = [Image.open(p).convert("RGB") for p in data["input_imgs"]]
    src_prompt, tar_prompt = data["source_prompt"], data["target_prompts"][0]

    pattern = str(Path(args.decodes_dir) / f"p{args.checkpoint}_view_*.png")
    decode_paths = sorted(glob.glob(pattern))
    if len(decode_paths) != len(source_images):
        raise ValueError(f"found {len(decode_paths)} decodes for {pattern}, expected {len(source_images)}")
    decoded = [Image.open(p).convert("RGB") for p in decode_paths]

    from transformers import CLIPModel, CLIPProcessor

    clip = CLIPModel.from_pretrained(args.clip_model).to(device).eval()
    processor = CLIPProcessor.from_pretrained(args.clip_model)
    with torch.no_grad():
        text = processor(text=[src_prompt, tar_prompt], return_tensors="pt", padding=True).to(device)
        text_features = torch.nn.functional.normalize(clip.get_text_features(**text), dim=-1)
        text_direction = torch.nn.functional.normalize(text_features[1] - text_features[0], dim=-1)
        source_features = clip.get_image_features(**processor(images=source_images, return_tensors="pt").to(device))
        decoded_features = clip.get_image_features(**processor(images=decoded, return_tensors="pt").to(device))
    image_direction = torch.nn.functional.normalize(decoded_features - source_features, dim=-1)
    per_view = (image_direction * text_direction[None]).sum(-1)

    print(f"checkpoint p{args.checkpoint}  per-view CLIP-Dir: "
          + " ".join(f"{v:.3f}" for v in per_view.tolist()))
    print(f"mean={float(per_view.mean()):.4f}  min={float(per_view.min()):.4f}  "
          f"max={float(per_view.max()):.4f}  std={float(per_view.std()):.4f}")


if __name__ == "__main__":
    main()
