"""G2.0 reward-separability audit; does not run diffusion editing."""
from __future__ import annotations
import argparse,json,random
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
import yaml
from PIL import Image
from evaluate_g0 import crops_from_gutter_grid
from evaluate_edits import dino_instance_consistency,lion_count
from mvflow.geometry import estimate_vggt_geometry
from .camera import camera_signature_error,extrinsics_to_c2w,fundamental,load_cameras

def dino_grids(model,images,size,device):
    mean=torch.tensor([.485,.456,.406],device=device)[None,:,None,None]
    std=torch.tensor([.229,.224,.225],device=device)[None,:,None,None]
    vals=[]
    for im in images:
        arr=torch.from_numpy(np.asarray(im.resize((size[1],size[0]),Image.Resampling.BILINEAR),dtype=np.float32).copy()).permute(2,0,1)/255
        vals.append(arr)
    x=(torch.stack(vals).to(device)-mean)/std
    with torch.no_grad():
        out=model(pixel_values=x).last_hidden_state[:,1:]
    gh,gw=size[0]//14,size[1]//14
    feat=F.normalize(out.reshape(len(images),gh,gw,-1),dim=-1)
    return feat

def epipolar_pair_score(ft,fs,Fmat,image_size,band_px=18.):
    ht,wt,c=ft.shape; hs,ws,_=fs.shape
    yt,xt=torch.meshgrid(torch.arange(ht,device=ft.device),torch.arange(wt,device=ft.device),indexing="ij")
    ys,xs=torch.meshgrid(torch.arange(hs,device=ft.device),torch.arange(ws,device=ft.device),indexing="ij")
    qt=torch.stack(((xt+.5)*image_size[1]/wt,(yt+.5)*image_size[0]/ht,torch.ones_like(xt)),dim=-1).reshape(-1,3).float()
    ps=torch.stack(((xs+.5)*image_size[1]/ws,(ys+.5)*image_size[0]/hs,torch.ones_like(xs)),dim=-1).reshape(-1,3).float()
    lines=qt@Fmat.to(ft).float()
    dist=(ps[:,None,:]*lines[None,:,:]).sum(-1).abs()/lines[None,:,0:2].norm(dim=-1).clamp_min(1e-6)
    valid=dist<=band_px
    sim=fs.reshape(-1,c)@ft.reshape(-1,c).T
    best=sim.masked_fill(~valid,-2).max(0).values
    return float(best[best>-1.5].mean())

def epipolar_set_score(features,Ks,c2ws,size):
    vals=[]
    for m in range(len(features)-1):
        n=m+1
        Fmn=fundamental(Ks[m],Ks[n],c2ws[m],c2ws[n])
        vals.append(epipolar_pair_score(features[m],features[n],Fmn,size))
        Fnm=fundamental(Ks[n],Ks[m],c2ws[n],c2ws[m])
        vals.append(epipolar_pair_score(features[n],features[m],Fnm,size))
    return float(np.mean(vals))

def spatial_preservation(source,candidate):
    return float((source*candidate).sum(-1).mean())

def percentile(correct,negatives,higher=True):
    if higher: return float(np.mean([correct>x for x in negatives]))
    return float(np.mean([correct<x for x in negatives]))

def main():
    p=argparse.ArgumentParser(); p.add_argument("--dataset_yaml",default="mv_edits_bear.yaml")
    p.add_argument("--transforms",default="mv_data/in2n/bear/transforms.json")
    p.add_argument("--g1",default=".pipeline/g1_seed10_edit.png")
    p.add_argument("--early_dir",default="outputs/Canonical_B21_EarlyConsensus_MV_FlowEdit_FLUX/FLUX/src_bear_9view/tar_0")
    p.add_argument("--out",default=".pipeline/g2_reward_audit"); p.add_argument("--device_number",type=int,default=0)
    p.add_argument("--reward_size",type=int,nargs=2,default=(364,490)); p.add_argument("--negatives",type=int,default=32)
    a=p.parse_args(); random.seed(0); torch.manual_seed(0)
    device=torch.device(f"cuda:{a.device_number}" if torch.cuda.is_available() else "cpu")
    data=yaml.safe_load(Path(a.dataset_yaml).read_text())[0]
    source=[Image.open(x).convert("RGB") for x in data["input_imgs"]]
    g1=crops_from_gutter_grid(a.g1)
    early=[Image.open(x).convert("RGB") for x in sorted(Path(a.early_dir).glob("output_*_view_*.png"))]
    if len(early)!=9: raise RuntimeError(f"expected 9 early outputs, got {len(early)}")
    Ks,c2ws=load_cameras(a.transforms,data["input_imgs"],tuple(a.reward_size)); Ks,c2ws=Ks.to(device),c2ws.to(device)

    from transformers import AutoModel,AutoImageProcessor,CLIPModel,CLIPProcessor
    dino=AutoModel.from_pretrained("facebook/dinov2-base").to(device).eval()
    dino_proc=AutoImageProcessor.from_pretrained("facebook/dinov2-base")
    clip=CLIPModel.from_pretrained("openai/clip-vit-large-patch14").to(device).eval()
    clip_proc=CLIPProcessor.from_pretrained("openai/clip-vit-large-patch14")

    feats={n:dino_grids(dino,ims,tuple(a.reward_size),device) for n,ims in (("source",source),("g1",g1),("early",early))}
    epi={n:epipolar_set_score(f,Ks,c2ws,tuple(a.reward_size)) for n,f in feats.items()}
    epi_neg=[]; spatial_neg=[]
    src=feats["source"]
    for _ in range(a.negatives):
        perm=torch.randperm(9,device=device)
        epi_neg.append(epipolar_set_score(src[perm],Ks,c2ws,tuple(a.reward_size)))
        shifted=torch.stack([torch.roll(src[i],(random.randint(-5,5),random.randint(-5,5)),dims=(0,1)) for i in range(9)])
        spatial_neg.append(spatial_preservation(src,shifted))
    spatial={n:spatial_preservation(src,f) for n,f in feats.items()}

    camera={}
    for name,ims in (("source",source),("g1",g1),("early",early)):
        geom=estimate_vggt_geometry(ims,device)
        pred=extrinsics_to_c2w(geom.extrinsics.to(device))
        camera[name]=camera_signature_error(pred,c2ws)
    cam_neg=[]
    source_geom=estimate_vggt_geometry(source,device)
    pred=extrinsics_to_c2w(source_geom.extrinsics.to(device))
    for _ in range(a.negatives):
        perm=torch.randperm(9,device=device)
        cam_neg.append(camera_signature_error(pred,c2ws[perm]))
    cam_scalar=lambda x:x["rotation_rad"]+x["distance_rel"]

    def identity_row(name,ims):
        masks=torch.zeros(len(ims),1,a.reward_size[0],a.reward_size[1])
        d=dino_instance_consistency(dino,dino_proc,ims,masks,device)
        lions,flags=lion_count(clip,clip_proc,ims,device,"a photo of a bear statue","a photo of a lion statue")
        return {"dino_instance":d,"lion_count":lions,"target_gate":lions==len(ims),"gated_identity":d if lions==len(ims) else 0.}
    ident={n:identity_row(n,ims) for n,ims in (("source",source),("g1",g1),("early",early))}

    gates={
      "epipolar_source_percentile":percentile(epi["source"],epi_neg,True),
      "camera_source_percentile":percentile(cam_scalar(camera["source"]),[cam_scalar(x) for x in cam_neg],False),
      "spatial_source_percentile":percentile(spatial["source"],spatial_neg,True),
      "anti_bear_collapse":ident["source"]["gated_identity"]==0.,
    }
    gates["passed"]=gates["epipolar_source_percentile"]>=.9 and gates["camera_source_percentile"]>=.9 and gates["spatial_source_percentile"]>=.9 and gates["anti_bear_collapse"]
    result={"reward_size":a.reward_size,"epipolar":epi,"epipolar_negative":epi_neg,"camera":camera,"camera_negative":cam_neg,"spatial":spatial,"spatial_negative":spatial_neg,"identity":ident,"gates":gates}
    out=Path(a.out); out.mkdir(parents=True,exist_ok=True); (out/"summary.json").write_text(json.dumps(result,indent=2)+"\n")

    # Generate side-by-side comparison grids
    def save_comparison_grid(src_imgs, edit_imgs, out_path, cols=3, cell=(248, 184)):
        import math
        rows = math.ceil(len(src_imgs) / cols)
        canvas_src = Image.new("RGB", (cols * cell[0], rows * cell[1]), "white")
        canvas_edit = Image.new("RGB", (cols * cell[0], rows * cell[1]), "white")
        for index, im in enumerate(src_imgs):
            resized = im.convert("RGB").resize(cell)
            canvas_src.paste(resized, ((index % cols) * cell[0], (index // cols) * cell[1]))
        for index, im in enumerate(edit_imgs):
            resized = im.convert("RGB").resize(cell)
            canvas_edit.paste(resized, ((index % cols) * cell[0], (index // cols) * cell[1]))
        combined = Image.new("RGB", (canvas_src.width + canvas_edit.width + 16, canvas_src.height), "white")
        combined.paste(canvas_src, (0, 0))
        combined.paste(canvas_edit, (canvas_src.width + 16, 0))
        combined.save(out_path, quality=95)
        print(f"Saved comparison grid to {out_path}")

    save_comparison_grid(source, g1, out / "source_vs_g1.jpg")
    save_comparison_grid(source, early, out / "source_vs_early.jpg")

    print(json.dumps({"epipolar":epi,"camera":camera,"spatial":spatial,"identity":ident,"gates":gates},indent=2))
if __name__=="__main__": main()
