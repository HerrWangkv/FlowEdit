"""Ground-truth camera and epipolar utilities for G2."""
from __future__ import annotations
import json
from pathlib import Path
import torch

def load_cameras(transforms_path, image_paths, out_size=None):
    data=json.loads(Path(transforms_path).read_text())
    frames={Path(f["file_path"]).name:f for f in data["frames"]}
    Ks=[]; c2ws=[]
    for path in image_paths:
        name=Path(path).name
        if name not in frames: raise KeyError(f"{name} missing from {transforms_path}")
        f=frames[name]
        K=torch.tensor([[f["fl_x"],0.,f["cx"]],[0.,f["fl_y"],f["cy"]],[0.,0.,1.]],dtype=torch.float32)
        if out_size is not None:
            oh,ow=out_size; K[0]*=ow/float(f["w"]); K[1]*=oh/float(f["h"])
        Ks.append(K); c2ws.append(torch.tensor(f["transform_matrix"],dtype=torch.float32))
    return torch.stack(Ks),torch.stack(c2ws)

def skew(t):
    x,y,z=t.unbind()
    return torch.stack((torch.stack((x*0,-z,y)),torch.stack((z,x*0,-x)),torch.stack((-y,x,x*0))))

def fundamental(Kt,Ks,c2w_t,c2w_s):
    Rt=c2w_t[:3,:3].T
    R=Rt@c2w_s[:3,:3]
    t=Rt@(c2w_s[:3,3]-c2w_t[:3,3])
    return torch.linalg.inv(Kt).T@skew(t)@R@torch.linalg.inv(Ks)

def safe_cdist(x, y, eps=1e-8):
    diff = x[:, None, :] - y[None, :, :]
    return torch.sqrt(diff.square().sum(-1) + eps)

def pairwise_camera_signature(c2ws):
    centers=c2ws[:,:3,3]
    d=safe_cdist(centers,centers)
    vals=d[d>0.001]
    median_val=vals.median().clamp_min(1e-8) if len(vals)>0 else torch.tensor(1.0,device=d.device)
    d=d/median_val
    R=c2ws[:,:3,:3]
    rel=R[:,None].transpose(-1,-2)@R[None,:]
    trace=rel.diagonal(dim1=-2,dim2=-1).sum(-1)
    angles=torch.acos(((trace-1)/2).clamp(-1.0 + 1e-6, 1.0 - 1e-6))
    return angles,d

def extrinsics_to_c2w(extrinsics):
    n=extrinsics.shape[0]
    bottom=torch.tensor([0.,0.,0.,1.],device=extrinsics.device).repeat(n,1)[:,None,:]
    return torch.linalg.inv(torch.cat((extrinsics,bottom),dim=1))

def camera_signature_error(pred_c2w,gt_c2w):
    pa,pd=pairwise_camera_signature(pred_c2w)
    ga,gd=pairwise_camera_signature(gt_c2w.to(pred_c2w))
    mask=~torch.eye(len(pa),dtype=torch.bool,device=pa.device)
    return {"rotation_rad":float((pa-ga).abs()[mask].mean()),"distance_rel":float((pd-gd).abs()[mask].mean())}
