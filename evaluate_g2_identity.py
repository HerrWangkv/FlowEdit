"""G2.2 identity re-measurement (inference only; no GPU training).

The G2.2 refinement driver's evaluate() never measured identity, which is the whole
point of the G1 identity reward. This adds it, post-hoc, over the already-decoded
baseline_view_*.png / guided_view_*.png:

  * cross-view DINO-Inst  -- reuses evaluate_edits.dino_instance_consistency (the exact
    G2.0/G1 protocol: whole-image DINOv2 patch-token mean, pairwise cosine) with an
    all-zero mask so the whole image is used;
  * per-view DINO cosine to the G1 identity anchor (crops of .pipeline/g1_seed10_edit.png);
  * source lion sanity via CLIP (documents the classifier false positive).

Discipline: source sanity is run and printed FIRST.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F
import yaml
from PIL import Image
from transformers import AutoModel, AutoImageProcessor, CLIPModel, CLIPProcessor

from evaluate_edits import dino_instance_consistency, lion_count
from evaluate_g0 import crops_from_gutter_grid


def dino_embeddings(dino, proc, images, device):
    """Whole-image DINOv2 patch-token mean per image (CLS dropped), L2-normalized --
    the same embedding dino_instance_consistency builds under an all-zero mask."""
    embs = []
    with torch.no_grad():
        for im in images:
            inputs = proc(images=im, return_tensors="pt").to(device)
            tokens = dino(**inputs).last_hidden_state[0, 1:]  # (N, D)
            embs.append(F.normalize(tokens.mean(0), dim=0))
    return torch.stack(embs)


def load_views(prefix, refinement_dir):
    paths = sorted(Path(refinement_dir).glob(f"{prefix}_view_*.png"))
    return [Image.open(p).convert("RGB") for p in paths]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--refinement_dir", default=".pipeline/g2_refinement")
    p.add_argument("--g1", default=".pipeline/g1_seed10_edit.png")
    p.add_argument("--dataset_yaml", default="mv_edits_bear.yaml")
    p.add_argument("--device_number", type=int, default=0)
    p.add_argument("--out", default=None, help="defaults to <refinement_dir>/identity.json")
    args = p.parse_args()

    device = torch.device(f"cuda:{args.device_number}" if torch.cuda.is_available() else "cpu")
    data = yaml.safe_load(Path(args.dataset_yaml).read_text())[0]
    source = [Image.open(x).convert("RGB") for x in data["input_imgs"]]
    baseline = load_views("baseline", args.refinement_dir)
    guided = load_views("guided", args.refinement_dir)
    g1_crops = crops_from_gutter_grid(args.g1)
    assert len(baseline) == len(guided) == len(source) == 9, (len(baseline), len(guided), len(source))

    dino = AutoModel.from_pretrained("facebook/dinov2-base").to(device).eval()
    dino_proc = AutoImageProcessor.from_pretrained("facebook/dinov2-base")
    clip = CLIPModel.from_pretrained("openai/clip-vit-large-patch14").to(device).eval()
    clip_proc = CLIPProcessor.from_pretrained("openai/clip-vit-large-patch14")

    # --- source sanity FIRST (discipline) ---------------------------------------------
    src_lions, src_flags = lion_count(clip, clip_proc, source, device,
                                      "a photo of a bear statue", "a photo of a lion statue")
    print(f"[SANITY] source lion_count = {src_lions}/9 (expect 0/9); flags={src_flags}")
    if src_lions != 0:
        fp = [i for i, f in enumerate(src_flags) if f]
        print(f"[SANITY] CLIP classifier FALSE POSITIVE on source view(s) {fp} -- "
              f"native-resolution bear misread as lion. Classifier defect, recorded.")

    # --- cross-view DINO-Inst (whole-image, zero mask) --------------------------------
    def dino_inst(ims):
        masks = torch.zeros(len(ims), 1, 16, 16)
        return float(dino_instance_consistency(dino, dino_proc, ims, masks, device))

    inst = {"source": dino_inst(source), "baseline": dino_inst(baseline), "guided": dino_inst(guided)}

    # --- per-view DINO cosine to G1 identity anchor -----------------------------------
    g1_emb = dino_embeddings(dino, dino_proc, g1_crops, device)
    anchor = {}
    for name, ims in (("baseline", baseline), ("guided", guided)):
        emb = dino_embeddings(dino, dino_proc, ims, device)
        per_view = (emb * g1_emb).sum(-1).tolist()
        anchor[name] = {"per_view": [round(v, 4) for v in per_view],
                        "mean": round(sum(per_view) / len(per_view), 4)}

    result = {
        "source_lion_sanity": {"count": src_lions, "flags": src_flags,
                               "note": "expect 0/9; CLIP false-positive recorded above"},
        "cross_view_dino_inst": {k: round(v, 4) for k, v in inst.items()},
        "g1_anchor_dino_cosine": anchor,
        "deltas": {
            "dino_inst_guided_minus_baseline": round(inst["guided"] - inst["baseline"], 4),
            "g1_anchor_guided_minus_baseline": round(anchor["guided"]["mean"] - anchor["baseline"]["mean"], 4),
        },
    }
    out = Path(args.out) if args.out else Path(args.refinement_dir) / "identity.json"
    out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
