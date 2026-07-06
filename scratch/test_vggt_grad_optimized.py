import torch
import torch.nn.functional as F
import numpy as np
from PIL import Image
from vggt.models.vggt import VGGT
from vggt.utils.pose_enc import pose_encoding_to_extri_intri

def main():
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Load VGGT
    print("Loading VGGT-1B...")
    model = VGGT.from_pretrained("facebook/VGGT-1B").to(device).eval()
    for p in model.parameters():
        p.requires_grad = False
    
    # Create dummy input with gradients (in float32, autocast will cast it)
    image_size = 378
    # 9 views
    x = torch.randn(9, 3, image_size, image_size, device=device, dtype=torch.float32, requires_grad=True)
    
    print("Running forward pass...")
    # VGGT takes (1, B, 3, H, W)
    with torch.amp.autocast('cuda', dtype=torch.bfloat16):
        prediction = model(x.unsqueeze(0))
    
    pose_enc = prediction["pose_enc"]
    print(f"Pose enc shape: {pose_enc.shape}")
    
    extrinsics, intrinsics = pose_encoding_to_extri_intri(pose_enc, (image_size, image_size))
    print(f"Extrinsics shape: {extrinsics.shape}")
    print(f"Intrinsics shape: {intrinsics.shape}")
    
    # Compute dummy loss
    loss = extrinsics.sum()
    print("Running backward pass...")
    loss.backward()
    
    print(f"Input gradient computed: {x.grad is not None}")
    if x.grad is not None:
        print(f"Gradient norm: {x.grad.norm().item()}")
        
if __name__ == "__main__":
    main()
