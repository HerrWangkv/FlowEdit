"""Compare VGGT and RoMa source-view warps on a common trusted region."""
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np
import torch, yaml
from PIL import Image, ImageDraw
from mvflow.evaluation import image_batch
from mvflow.geometry import estimate_vggt_geometry, warp_tensor

def load_roma_cache(path, expected_pair, expected_size):
    blob = torch.load(path, map_location="cpu", weights_only=True)
    pair, size = tuple(blob.get("pair", ())), tuple(blob.get("eval_size", ()))
    if pair != tuple(expected_pair):
        raise ValueError(f"{path}: pair {pair} != expected {tuple(expected_pair)}")
    if size != tuple(expected_size):
        raise ValueError(f"{path}: eval_size {size} != expected {tuple(expected_size)}")
    flow, cert = blob["flow"].float(), blob["certainty"].float()
    h, w = expected_size
    if flow.shape != (2, h, w) or cert.shape != (h, w):
        raise ValueError(f"{path}: invalid flow/certainty shapes")
    return flow[None], cert[None, None]

def sampling_valid_mask(flow):
    _, _, h, w = flow.shape
    yy, xx = torch.meshgrid(torch.arange(h, device=flow.device), torch.arange(w, device=flow.device), indexing="ij")
    sx, sy = xx[None, None] + flow[:, 0:1], yy[None, None] + flow[:, 1:2]
    return (sx >= 0) & (sx <= w - 1) & (sy >= 0) & (sy <= h - 1)

def common_comparison_mask(vggt_weight, roma_flow, roma_certainty, threshold=0.5):
    return (vggt_weight > 0) & (roma_certainty > threshold) & sampling_valid_mask(roma_flow)

def _mean(value, mask):
    return float((value * mask).sum() / mask.sum().clamp_min(1))

def masked_metrics(target, warped, mask):
    l1 = _mean((target - warped).abs().mean(1, keepdim=True), mask)
    mse = _mean((target - warped).square().mean(1, keepdim=True), mask)
    tx, wx = target[..., 1:] - target[..., :-1], warped[..., 1:] - warped[..., :-1]
    ty, wy = target[..., 1:, :] - target[..., :-1, :], warped[..., 1:, :] - warped[..., :-1, :]
    mx, my = mask[..., 1:] & mask[..., :-1], mask[..., 1:, :] & mask[..., :-1, :]
    edge = float((((tx-wx).abs().mean(1, keepdim=True)*mx).sum()+((ty-wy).abs().mean(1, keepdim=True)*my).sum())/(mx.sum()+my.sum()).clamp_min(1))
    return {"rgb_l1": l1, "psnr": float(-10*np.log10(max(mse, 1e-12))), "edge_l1": edge}

def pair_gate(coverage, vggt, roma):
    gain = (vggt["rgb_l1"]-roma["rgb_l1"])/max(vggt["rgb_l1"], 1e-12)
    out = {"coverage_ok": coverage >= .10, "rgb_10pct_ok": gain >= .10,
           "edge_ok": roma["edge_l1"] < vggt["edge_l1"],
           "not_worse_5pct": roma["rgb_l1"] <= 1.05*vggt["rgb_l1"],
           "rgb_relative_gain": gain}
    out["accepted"] = all(out[k] for k in ("coverage_ok","rgb_10pct_ok","edge_ok","not_worse_5pct"))
    return out

def overall_verdict(rows):
    c=sum(r["gate"]["coverage_ok"] for r in rows); rgb=sum(r["gate"]["rgb_10pct_ok"] for r in rows)
    edge=sum(r["gate"]["edge_ok"] for r in rows)
    safe=all(r["gate"]["not_worse_5pct"] for r in rows if r["gate"]["coverage_ok"])
    return {"coverage_pass_pairs":c,"rgb_pass_pairs":rgb,"edge_pass_pairs":edge,
            "no_accepted_region_worse_5pct":safe,"passed":c>=6 and rgb>=6 and edge>=6 and safe}

def _pil(x):
    return Image.fromarray((x.detach().clamp(0,1).permute(1,2,0).cpu().numpy()*255).astype("uint8"))

def save_panel(path, target, source, vggt, roma, mask):
    rv=(target-vggt).abs().mean(0,keepdim=True).repeat(3,1,1)/.25
    rr=(target-roma).abs().mean(0,keepdim=True).repeat(3,1,1)/.25
    items=[("target",target),("source",source),("VGGT",vggt),("RoMa",roma),("common mask",mask.float().repeat(3,1,1)),("VGGT residual",rv),("RoMa residual",rr)]
    thumbs=[]
    for label,x in items:
        im=_pil(x); h=round(im.height*320/im.width); im=im.resize((320,h),Image.Resampling.BILINEAR)
        canvas=Image.new("RGB",(320,h+28),"white"); canvas.paste(im,(0,28)); ImageDraw.Draw(canvas).text((8,7),label,fill="black"); thumbs.append(canvas)
    panel=Image.new("RGB",(320*len(thumbs),thumbs[0].height),"white")
    for i,im in enumerate(thumbs): panel.paste(im,(320*i,0))
    panel.save(path)

def main():
    p=argparse.ArgumentParser(); p.add_argument("--dataset_yaml",default="mv_edits_bear.yaml")
    p.add_argument("--roma_dir",default=".pipeline/roma_cache"); p.add_argument("--out_dir",default=".pipeline/warp_validation")
    p.add_argument("--eval_size",type=int,nargs=2,default=(736,992)); p.add_argument("--device_number",type=int,default=0)
    p.add_argument("--certainty",type=float,default=.5); a=p.parse_args()
    device=torch.device(f"cuda:{a.device_number}" if torch.cuda.is_available() else "cpu")
    data=yaml.safe_load(Path(a.dataset_yaml).read_text())[0]; images=[Image.open(x).convert("RGB") for x in data["input_imgs"]]
    size=tuple(a.eval_size); batch=image_batch(images,size,device); geometry=estimate_vggt_geometry(images,device)
    edges={(e.target,e.source):e for e in geometry.build_edges(size,device,edge_mode="adjacent")}
    out=Path(a.out_dir); out.mkdir(parents=True,exist_ok=True); rows=[]
    for m in range(len(images)-1):
        n=m+1; edge=edges[(m,n)]
        rf,cert=load_roma_cache(Path(a.roma_dir)/f"roma_{m}_{n}.pt",(m,n),size); rf,cert=rf.to(device),cert.to(device)
        mask=common_comparison_mask(edge.weight,rf,cert,a.certainty); cov=float(mask.float().mean())
        target,source=batch[m:m+1],batch[n:n+1]; vw,rw=warp_tensor(source,edge.flow),warp_tensor(source,rf)
        identity=masked_metrics(target,source,mask); vg=masked_metrics(target,vw,mask); ro=masked_metrics(target,rw,mask); gate=pair_gate(cov,vg,ro)
        rows.append({"pair":[m,n],"coverage":cov,"identity":identity,"vggt":vg,"roma":ro,"gate":gate})
        save_panel(out/f"pair_{m}_{n}.png",target[0],source[0],vw[0],rw[0],mask[0])
        print(f"{(m,n)}: cov={cov:.3f} L1 VGGT={vg['rgb_l1']:.4f} RoMa={ro['rgb_l1']:.4f} gain={gate['rgb_relative_gain']:+.1%} edge VGGT={vg['edge_l1']:.4f} RoMa={ro['edge_l1']:.4f} accept={gate['accepted']}")
    summary={"dataset":a.dataset_yaml,"eval_size":list(size),"certainty_threshold":a.certainty,"pairs":rows,"verdict":overall_verdict(rows)}
    (out/"summary.json").write_text(json.dumps(summary,indent=2)+"\n"); print(json.dumps(summary["verdict"],indent=2))
if __name__=="__main__": main()
