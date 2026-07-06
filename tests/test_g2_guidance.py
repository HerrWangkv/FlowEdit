import unittest
import torch
import torch.nn.functional as F
from PIL import Image
from mvflow.guidance import EndpointGuidance


class MockVAEConfig:
    def __init__(self):
        self.scaling_factor = 0.18215
        self.shift_factor = 0.0


class MockVAE(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.config = MockVAEConfig()

    def decode(self, denorm, return_dict=False):
        B, C, H, W = denorm.shape
        decoded = denorm[:, :3]
        decoded = F.interpolate(decoded, size=(H * 8, W * 8), mode="bilinear", align_corners=True)
        return (decoded,)


class MockPipeline:
    def __init__(self):
        self.vae = MockVAE()
        self.vae_scale_factor = 8

    def _unpack_latents(self, packed, height, width, scale_factor):
        B, L, C = packed.shape
        H_lat = height // 8
        W_lat = width // 8
        reshaped = packed.reshape(B, H_lat // 2, W_lat // 2, 2, 2, 16)
        unpacked = reshaped.permute(0, 5, 1, 3, 2, 4).reshape(B, 16, H_lat, W_lat)
        return unpacked


class EndpointGuidanceTests(unittest.TestCase):
    def setUp(self):
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        c2ws = torch.eye(4).repeat(9, 1, 1)
        for i in range(9):
            c2ws[i, 0, 3] = float(i)
        self.gt_c2ws = c2ws.to(self.device)
        self.source_images = [Image.new("RGB", (378, 378), "white") for _ in range(9)]
        self.orig_height = 96
        self.orig_width = 128

    def test_zero_guidance_is_exact_stock(self):
        # lambda=0 must be a bit-exact identity: same tensor object semantics, no models.
        guidance = EndpointGuidance(
            device=self.device,
            gt_c2ws=self.gt_c2ws,
            source_images=self.source_images,
            orig_height=self.orig_height,
            orig_width=self.orig_width,
            lambda_cam=0.0,
            lambda_spatial=0.0,
            lambda_identity=0.0,
        )
        self.assertFalse(hasattr(guidance, "vggt_model"))  # no model was loaded at all
        pipe = MockPipeline()
        zt_tar = torch.randn(9, 48, 64, device=self.device)
        target_velocity = torch.randn(9, 48, 64, device=self.device)
        output = guidance(pipe, zt_tar, target_velocity, t_i=0.5, progress=0.2)
        self.assertTrue(torch.equal(output, target_velocity))

    def test_guidance_backprops_under_outer_no_grad(self):
        # FlowEditFLUX is @torch.no_grad; the correction must still build a graph and
        # modify the velocity. Spatial-only keeps this light (DINO + CLIP, no VGGT).
        guidance = EndpointGuidance(
            device=self.device,
            gt_c2ws=self.gt_c2ws,
            source_images=self.source_images,
            orig_height=self.orig_height,
            orig_width=self.orig_width,
            lambda_cam=0.0,
            lambda_spatial=0.1,
            lambda_identity=0.0,
            lr=0.05,
        )
        # Force the target-lion gate on so this test isolates the enable_grad path
        # (white mock images would otherwise be gated out -- covered by the gate itself).
        guidance._target_gate = lambda images: (
            torch.ones(images.shape[0], device=images.device),
            torch.zeros(images.shape[0], device=images.device),
        )
        pipe = MockPipeline()
        zt_tar = torch.randn(9, 48, 64, device=self.device)
        target_velocity = torch.randn(9, 48, 64, device=self.device)
        with torch.no_grad():  # replicate the FlowEditFLUX decorator
            output = guidance(pipe, zt_tar, target_velocity, t_i=0.5, progress=0.2)
        self.assertEqual(output.shape, target_velocity.shape)
        self.assertFalse(torch.equal(output, target_velocity))
        self.assertTrue(torch.isfinite(output).all())

    def test_g1_identity_guidance(self):
        import tempfile
        from PIL import Image
        with tempfile.NamedTemporaryFile(suffix=".png") as tmp:
            grid_img = Image.new("RGB", (1552, 1168), "white")
            grid_img.save(tmp.name)
            
            guidance = EndpointGuidance(
                device=self.device,
                gt_c2ws=self.gt_c2ws,
                source_images=self.source_images,
                orig_height=self.orig_height,
                orig_width=self.orig_width,
                lambda_cam=0.0,
                lambda_spatial=0.0,
                lambda_identity=0.1,
                g1_image_path=tmp.name,
                lr=0.05,
            )
            guidance._target_gate = lambda images: (
                torch.ones(images.shape[0], device=images.device),
                torch.zeros(images.shape[0], device=images.device),
            )
            
            pipe = MockPipeline()
            zt_tar = torch.randn(9, 48, 64, device=self.device)
            target_velocity = torch.randn(9, 48, 64, device=self.device)
            with torch.no_grad():
                output = guidance(pipe, zt_tar, target_velocity, t_i=0.5, progress=0.2)
            self.assertEqual(output.shape, target_velocity.shape)
            self.assertFalse(torch.equal(output, target_velocity))
            self.assertTrue(torch.isfinite(output).all())


if __name__ == "__main__":
    unittest.main()
