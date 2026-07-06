"""Differentiable camera pose + spatial-preservation endpoint guidance (G2.1).

Per-view frozen FlowEdit exposes a clean endpoint prediction X0 = Zt - t*V at every
active step; this module applies a bounded, differentiable proximal correction to the
target velocity so the joint 9-view endpoint moves toward the GT camera geometry while
preserving the source spatial/background layout.

Reward composition (pre-registered from the G2.0 separability audit):
  * primary #1  VGGT relative camera signature vs GT           (gradient)
  * primary #2  same-view DINO spatial/background preservation (gradient)
  * gate        target-lion CLIP margin gates the spatial term so the consistency
                reward can never credit an un-edited bear                (detached)
  * epipolar DINO stays a diagnostic in the eval script, NOT in this gradient
  * no G1 identity reward this round (that is G2.2)

FlowEditFLUX is wrapped in ``@torch.no_grad``; the correction graph is built explicitly
inside ``torch.enable_grad`` and only the detached corrected velocity is returned, so the
outer trajectory stays inference-mode and ``lambda=0`` is bit-exact stock FlowEdit.
"""
from __future__ import annotations
import time
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import CLIPModel, CLIPProcessor, AutoModel
from vggt.models.vggt import VGGT
from vggt.utils.pose_enc import pose_encoding_to_extri_intri
from experiments.g2_reward.camera import extrinsics_to_c2w, pairwise_camera_signature


def _pairwise_signature_smooth(c2ws):
    """Gradient-safe pairwise camera signature for the guidance loss.

    Differs from ``pairwise_camera_signature`` (used for reporting) only in numerics:
      * rotation uses cos(angle)=(trace-1)/2 directly, NOT ``acos`` -- acos has an
        infinite derivative at +-1 (identical relative rotations) which produced NaN
        gradients through VGGT;
      * distances use sqrt(.+eps) instead of ``torch.cdist`` whose zero diagonal has a
        NaN gradient.
    cos(angle) is monotonic in the angle over [0, pi], so it is a valid, well-behaved
    surrogate for a gradient direction.
    """
    centers = c2ws[:, :3, 3]
    diff = centers[:, None, :] - centers[None, :, :]
    d = (diff.pow(2).sum(-1) + 1e-8).sqrt()
    eye = torch.eye(len(centers), dtype=torch.bool, device=d.device)
    off = d[~eye]
    median = off.median().clamp_min(1e-8) if off.numel() else torch.ones((), device=d.device)
    d = d / median
    R = c2ws[:, :3, :3]
    rel = R[:, None].transpose(-1, -2) @ R[None, :]
    trace = rel.diagonal(dim1=-2, dim2=-1).sum(-1)
    cos_angle = ((trace - 1) / 2).clamp(-1.0, 1.0)
    return cos_angle, d


def camera_signature_loss_diff(pred_c2w, gt_c2w):
    """Gauge-invariant L1 between predicted and GT pairwise camera signatures (smooth)."""
    pa, pd = _pairwise_signature_smooth(pred_c2w)
    ga, gd = _pairwise_signature_smooth(gt_c2w.to(pred_c2w))
    mask = ~torch.eye(len(pa), dtype=torch.bool, device=pa.device)
    rot_loss = (pa - ga).abs()[mask].mean()
    dist_loss = (pd - gd).abs()[mask].mean()
    return rot_loss, dist_loss


class EndpointGuidance:
    def __init__(
        self,
        device: torch.device,
        gt_c2ws: torch.Tensor,
        source_images: list[Image.Image],
        orig_height: int,
        orig_width: int,
        lambda_cam: float = 0.5,
        lambda_spatial: float = 1.0,
        lambda_identity: float = 0.0,
        g1_image_path: str | None = None,
        lr: float = 0.1,
        image_size: int = 378,
        max_grad_norm: float = 1.0,
        decode_chunk: int = 1,
        guidance_device: torch.device | None = None,
        aspect_preserving: bool = False,
        latent_downscale: int = 1,
        bounded_step: bool = False,
        source_text: str = "a photo of a stone bear statue",
        target_text: str = "a photo of a stone lion statue",
    ):
        self.device = device
        # Reward models (VGGT/DINO/CLIP) can live on a second GPU so the joint 9-view
        # VGGT grad graph does not have to co-reside with the FLUX transformer. Autograd
        # flows across the device boundary via the differentiable .to() copy.
        self.gdev = guidance_device if guidance_device is not None else device
        self.decode_chunk = decode_chunk
        self.gt_c2ws = gt_c2ws.to(self.gdev)
        self.orig_height = orig_height
        self.orig_width = orig_width
        self.lambda_cam = lambda_cam
        self.lambda_spatial = lambda_spatial
        self.lambda_identity = lambda_identity
        self.lr = lr
        self.image_size = image_size
        self.max_grad_norm = max_grad_norm
        self.aspect_preserving = aspect_preserving
        self.latent_downscale = max(1, latent_downscale)
        self.bounded_step = bounded_step
        # Reward-model input size. Square (image_size, image_size) reproduces the earlier
        # default; aspect-preserving keeps the source W:H so VGGT's proxy matches the GT
        # camera aspect ratio (both dims snapped to the DINO/VGGT patch multiple of 14).
        if aspect_preserving:
            # image_size sets the LONGER side (keeps the token budget <= the square
            # image_size^2 that G2.1 validated); the shorter side follows the source W:H.
            ar = orig_width / orig_height  # W / H
            r14 = lambda n: max(14, int(round(n / 14)) * 14)
            if ar >= 1.0:  # landscape: width is the long side
                rw, rh = r14(image_size), r14(image_size / ar)
            else:
                rh, rw = r14(image_size), r14(image_size * ar)
            self.reward_hw = (rh, rw)
        else:
            self.reward_hw = (image_size, image_size)

        print(
            f"Initializing EndpointGuidance (lambda_cam={lambda_cam}, lambda_spatial="
            f"{lambda_spatial}, lambda_identity={lambda_identity}, lr={lr}, image_size={image_size}, max_grad_norm={max_grad_norm})"
        )
        # lambda=0 must be exactly stock FlowEdit -> skip every model load and every op.
        if lambda_cam == 0.0 and lambda_spatial == 0.0 and lambda_identity == 0.0:
            return

        gdev = self.gdev
        print(f"  reward models on {gdev}, FLUX/VAE on {device}")
        self.vggt_model = VGGT.from_pretrained("facebook/VGGT-1B").to(gdev).eval()
        self.dino_model = AutoModel.from_pretrained("facebook/dinov2-base").to(gdev).eval()
        self.clip_model = CLIPModel.from_pretrained("openai/clip-vit-large-patch14").to(gdev).eval()
        self.clip_processor = CLIPProcessor.from_pretrained("openai/clip-vit-large-patch14")
        for model in (self.vggt_model, self.dino_model, self.clip_model):
            for p in model.parameters():
                p.requires_grad = False

        # DINO ImageNet normalization.
        self.dino_mean = torch.tensor([0.485, 0.456, 0.406], device=gdev)[None, :, None, None]
        self.dino_std = torch.tensor([0.229, 0.224, 0.225], device=gdev)[None, :, None, None]
        # CLIP normalization (openai/clip-vit-large-patch14).
        self.clip_mean = torch.tensor([0.48145466, 0.4578275, 0.40821073], device=gdev)[None, :, None, None]
        self.clip_std = torch.tensor([0.26862954, 0.26130258, 0.27577711], device=gdev)[None, :, None, None]

        # Cache source DINO features (the spatial-preservation reference), resized to the
        # same reward grid as the target endpoint so the per-token cosine is aligned.
        with torch.no_grad():
            self.source_features = self._extract_dino_features(self._to_reward_batch(source_images))

        # Cache G1 identity features (the identity reference).
        if g1_image_path is not None and lambda_identity != 0.0:
            from evaluate_g0 import crops_from_gutter_grid
            g1_images = crops_from_gutter_grid(g1_image_path)
            with torch.no_grad():
                self.g1_features = self._extract_dino_features(self._to_reward_batch(g1_images))
        else:
            self.g1_features = None

        # Cache CLIP text features for the target-lion gate.
        tok = self.clip_processor(text=[source_text, target_text], return_tensors="pt", padding=True)
        tok = {k: v.to(gdev) for k, v in tok.items()}
        with torch.no_grad():
            self.clip_text = F.normalize(self.clip_model.get_text_features(**tok), dim=-1)  # (2, D)

    def _to_reward_batch(self, images):
        """Resize a list of PIL images to the reward grid (reward_hw) on the reward GPU."""
        h, w = self.reward_hw
        arrs = [
            torch.from_numpy(
                np.asarray(im.resize((w, h), Image.Resampling.BILINEAR), dtype=np.float32).copy()
            ).permute(2, 0, 1) / 255.0
            for im in images
        ]
        return torch.stack(arrs).to(self.gdev)

    def _extract_dino_features(self, x):
        # x: (B, 3, H, W) in [0, 1].
        x_norm = (x - self.dino_mean) / self.dino_std
        out = self.dino_model(pixel_values=x_norm).last_hidden_state[:, 1:]
        return F.normalize(out, dim=-1)

    @torch.no_grad()
    def _target_gate(self, images):
        """Hard target-lion gate g_v in {0,1}: is view v on the lion side of the margin?

        Detached and tuning-free. Gates the spatial-preservation reward so it can never
        credit a view that is still an un-edited bear (the G2.0 anti-bear-collapse gate).
        Returns (gate (V,), margin (V,)).
        """
        clip_in = F.interpolate(images, size=(224, 224), mode="bilinear", align_corners=False)
        clip_in = (clip_in - self.clip_mean) / self.clip_std
        feat = F.normalize(self.clip_model.get_image_features(pixel_values=clip_in), dim=-1)
        sims = feat @ self.clip_text.T  # (V, 2): [:,0]=source/bear, [:,1]=target/lion
        margin = sims[:, 1] - sims[:, 0]
        return (margin > 0).float(), margin

    def __call__(self, pipe, zt_tar, target_velocity, t_i, progress):
        # lambda=0 -> exact identity (stock FlowEdit); no graph, no models touched.
        if self.lambda_cam == 0.0 and self.lambda_spatial == 0.0 and self.lambda_identity == 0.0:
            return target_velocity

        t_start = time.time()
        # FlowEditFLUX is @torch.no_grad; build the correction graph explicitly.
        with torch.enable_grad():
            v_tar_grad = target_velocity.detach().clone().requires_grad_(True)
            # Clean endpoint prediction of the target trajectory.
            x0_tar_pred = zt_tar.detach() - t_i * v_tar_grad
            spatial_x0 = pipe._unpack_latents(
                x0_tar_pred, self.orig_height, self.orig_width, pipe.vae_scale_factor
            )

            # Downsample the latents to the reward scale first to shrink the VAE decoder
            # activation graph. aspect_preserving keeps the 4:3 latent aspect (e.g. 92x124
            # -> 46x62, decode 368x496) so VGGT's proxy matches the GT camera aspect; the
            # legacy branch squishes to a square (an audited confound).
            if self.aspect_preserving:
                dh = max(1, spatial_x0.shape[2] // self.latent_downscale)
                dw = max(1, spatial_x0.shape[3] // self.latent_downscale)
                spatial_x0_low = F.interpolate(
                    spatial_x0, size=(dh, dw), mode="bilinear", align_corners=True
                )
            else:
                target_lat_size = (self.image_size + 7) // 8
                spatial_x0_low = F.interpolate(
                    spatial_x0, size=(target_lat_size, target_lat_size),
                    mode="bilinear", align_corners=True
                )

            # Decode on the FLUX device (VAE resides there -- G2.1's validated split), NOT
            # on the reward GPU: the tiny downsampled latent makes the decode cheap on the
            # FLUX card and leaves the whole reward GPU for the joint 9-view VGGT graph,
            # which OOMs at image_size=378 if the VAE co-resides with it.
            # Use the actual VAE parameters dtype for VAE decode autocasting.
            # This ensures FP16 autocasting is used on Turing GPUs, which lack hardware bfloat16 engines.
            vae_dtype = next(pipe.vae.parameters(), spatial_x0_low).dtype  # default: a param-less mock VAE
            with torch.amp.autocast("cuda", dtype=vae_dtype):
                denorm = spatial_x0_low / pipe.vae.config.scaling_factor + pipe.vae.config.shift_factor
                # Chunked decode: the VAE decoder's forward peak (high-res group_norm)
                # scales with batch, so decode a few views at a time. The graph is kept
                # across chunks; VAE gradient checkpointing recomputes each in backward.
                chunks = []
                for s in range(0, denorm.shape[0], self.decode_chunk):
                    dec = pipe.vae.decode(denorm[s : s + self.decode_chunk], return_dict=False)[0]
                    chunks.append((dec / 2.0 + 0.5).clamp(0.0, 1.0))
                images = torch.cat(chunks, dim=0)
                resized = F.interpolate(
                    images, size=self.reward_hw, mode="bilinear", align_corners=True
                )

            # Hand the decoded views to the reward GPU as fp32 (differentiable copy; grad
            # flows back to the FLUX-device velocity through this boundary).
            resized = resized.to(self.gdev, dtype=torch.float32)
            images = images.to(self.gdev, dtype=torch.float32)

            # DINO-based rewards (same-view spatial preservation and G1 identity)
            loss_spatial = torch.zeros((), device=self.gdev)
            loss_identity = torch.zeros((), device=self.gdev)
            gate_count = 0
            margin_mean = 0.0
            if self.lambda_spatial != 0.0 or (self.lambda_identity != 0.0 and self.g1_features is not None):
                target_features = self._extract_dino_features(resized)
                gate, margin = self._target_gate(images.detach())
                gate_count = int(gate.sum().item())
                margin_mean = float(margin.mean().item())
                
                if self.lambda_spatial != 0.0:
                    sim_v = (self.source_features * target_features).sum(-1).mean(-1)  # (V,)
                    # Only gated (lion-side) views credit spatial preservation.
                    loss_spatial = -(gate * sim_v).sum() / gate.sum().clamp_min(1.0)
                if self.lambda_identity != 0.0 and self.g1_features is not None:
                    g1_sim_v = (self.g1_features * target_features).sum(-1).mean(-1)  # (V,)
                    # Only gated (lion-side) views credit G1 identity preservation.
                    loss_identity = -(gate * g1_sim_v).sum() / gate.sum().clamp_min(1.0)

            total_loss = self.lambda_spatial * loss_spatial + self.lambda_identity * loss_identity

            # primary #1: VGGT relative camera signature vs GT. Guarded: if VGGT is
            # non-differentiable (internal inference_mode / argmax), degrade to
            # spatial-only and record it -- a legitimate probe finding, not a crash.
            loss_cam = torch.zeros((), device=self.gdev)
            rot_l = dist_l = 0.0
            self.cam_status = "ok"
            if self.lambda_cam != 0.0:
                try:
                    prediction = self.vggt_model(resized.unsqueeze(0))
                    extrinsics, _ = pose_encoding_to_extri_intri(
                        prediction["pose_enc"], self.reward_hw
                    )
                    pred_c2ws = extrinsics_to_c2w(extrinsics[0].float())
                    rot_loss, dist_loss = camera_signature_loss_diff(pred_c2ws, self.gt_c2ws)
                    loss_cam = rot_loss + dist_loss
                    rot_l, dist_l = float(rot_loss.item()), float(dist_loss.item())
                    total_loss = total_loss + self.lambda_cam * loss_cam
                except Exception as exc:  # noqa: BLE001
                    self.cam_status = f"non-diff: {type(exc).__name__}: {str(exc)[:80]}"
                    print(f"[G2.2] camera term degraded ({self.cam_status})")

            grad = torch.autograd.grad(total_loss, v_tar_grad, allow_unused=True)[0]

        if grad is None or not torch.isfinite(grad).all():
            # Non-differentiable path (e.g. VGGT argmax) or blow-up: record, no correction.
            print(
                f"[G2.2] progress={progress:.3f} sig={float(t_i):.3f} "
                f"cam={float(loss_cam):.4f}(rot={rot_l:.4f},dist={dist_l:.4f}) "
                f"spatial={float(loss_spatial):.4f} ident={float(loss_identity):.4f} "
                f"gate={gate_count}/{zt_tar.shape[0]} margin={margin_mean:+.4f} "
                f"grad=NONE/NONFINITE -> no correction "
                f"time={time.time() - t_start:.2f}s"
            )
            return target_velocity

        raw_norm = grad.norm()
        if self.bounded_step:
            # G2.1's validated bounded proximal step: v <- v - lr * clip(grad, max_grad_norm).
            # |Delta v| <= lr * max_grad_norm (~0.1), gradient-magnitude-aware.
            grad_c = grad
            if raw_norm > self.max_grad_norm:
                grad_c = grad_c * (self.max_grad_norm / (raw_norm + 1e-8))
            velocity_correction = self.lr * grad_c
        else:
            # View-relative norm scaling: scale each view's gradient to be exactly self.lr
            # of the corresponding target velocity's norm. Magnitude-blind (audited: this
            # pushes ~50% of the velocity along a possibly-noise-level gradient direction).
            v_norms = target_velocity.norm(dim=(1, 2), keepdim=True)  # (V, 1, 1)
            grad_norms = grad.norm(dim=(1, 2), keepdim=True)  # (V, 1, 1)
            grad_scaled = grad * (v_norms / (grad_norms + 1e-8))
            velocity_correction = self.lr * grad_scaled
        guided_v = target_velocity - velocity_correction

        vcorr = float(velocity_correction.norm().item())
        endpoint_corr = float(t_i) * vcorr  # dX0 = -t * dV
        print(
            f"[G2.2] progress={progress:.3f} sig={float(t_i):.3f} "
            f"loss={float(total_loss):.4f} cam={float(loss_cam):.4f}(rot={rot_l:.4f},dist={dist_l:.4f}) "
            f"spatial={float(loss_spatial):.4f} ident={float(loss_identity):.4f} "
            f"gate={gate_count}/{zt_tar.shape[0]} margin={margin_mean:+.4f} "
            f"grad_norm={float(raw_norm):.4f} v_corr={vcorr:.4f} x0_corr={endpoint_corr:.4f} "
            f"time={time.time() - t_start:.2f}s"
        )
        # Clear CUDA cache at the end of every active step to prevent OOM
        import gc
        gc.collect()
        torch.cuda.empty_cache()

        return guided_v.detach()
