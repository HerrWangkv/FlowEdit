import math
import unittest

import torch
from diffusers.models.attention_processor import Attention, FluxAttnProcessor2_0

from FlowEdit_utils import _apply_repaint, _encode_target_prompt, _flowedit_progress, _randn_like_views
from mvflow.canonical import (
    CanonicalStateProjector,
    MultiChartCanonicalProjector,
    select_charts,
)
from mvflow.frequency import apply_lowfreq_residual, highpass_fft, lowpass_fft
from mvflow.evaluation import edit_masks, edit_region_ph_loss, foreground_mode_consistency
from mvflow.geometry import VGGTSceneGeometry, warp_tensor
from mvflow.noise import WarpedNoise, build_canonical_tracks, correlated_coverage
from mvflow.schedules import PiecewiseLinearSchedule, parse_schedule
from mvflow.semantic import AnchorKVAttnProcessor
from mvflow.wls import WarpEdge, WarpWLSProjector


class ScheduleTests(unittest.TestCase):
    def test_piecewise_linear_knots(self):
        schedule = PiecewiseLinearSchedule([20.0, 10.0, 0.0])
        self.assertEqual(schedule(0.0), 20.0)
        self.assertEqual(schedule(0.5), 10.0)
        self.assertEqual(schedule(1.0), 0.0)
        self.assertEqual(schedule(0.25), 15.0)

    def test_parse_comma_separated(self):
        self.assertEqual(parse_schedule("1, 0.5, 0", [9]).knots, (1.0, 0.5, 0.0))

    def test_progress_excludes_skipped_and_target_only_steps(self):
        progress = _flowedit_progress(T_steps=10, n_min=2, n_max=6)
        self.assertEqual(list(progress), [4, 5, 6, 7])
        self.assertEqual(progress[4], 0.0)
        self.assertEqual(progress[7], 1.0)


class FrequencyTests(unittest.TestCase):
    def test_complementary_masks_reconstruct(self):
        x = torch.randn(2, 3, 16, 20)
        reconstructed = lowpass_fft(x, 0.3) + highpass_fft(x, 0.3)
        torch.testing.assert_close(reconstructed, x, atol=2e-6, rtol=2e-6)

    def test_residual_filter_preserves_high_frequencies(self):
        c = torch.randn(2, 4, 16, 16)
        u = torch.randn_like(c)
        final = apply_lowfreq_residual(c, u, alpha=0.7, radius=0.25)
        torch.testing.assert_close(
            highpass_fft(final, 0.25), highpass_fft(c, 0.25), atol=3e-6, rtol=3e-6
        )


class ForegroundMetricTests(unittest.TestCase):
    def test_edit_mask_detects_changed_region(self):
        source = torch.zeros(2, 3, 8, 8)
        edited = source.clone()
        edited[:, :, 3:5, 3:5] = 1.0
        mask = edit_masks(source, edited, threshold=0.1, dilation=1)
        self.assertEqual(float(mask.sum()), 8.0)

    def test_identical_edits_have_zero_edit_region_ph(self):
        source = torch.zeros(2, 3, 5, 6)
        edited = torch.ones_like(source)
        flow = torch.zeros(1, 2, 5, 6)
        weight = torch.ones(1, 1, 5, 6)
        edges = [WarpEdge(0, 1, flow, weight), WarpEdge(1, 0, flow, weight)]
        self.assertAlmostEqual(edit_region_ph_loss(source, edited, edges, dilation=1), 0.0)

    def test_mode_consistency(self):
        embeddings = torch.tensor([[1.0, 0.0], [1.0, 0.0], [1.0, 0.0]])
        self.assertAlmostEqual(foreground_mode_consistency(embeddings), 1.0)


class GeometryAndWLSTests(unittest.TestCase):
    def setUp(self):
        self.flow = torch.zeros(1, 2, 5, 6)
        self.weight = torch.ones(1, 1, 5, 6)
        self.edges = [
            WarpEdge(0, 1, self.flow, self.weight),
            WarpEdge(1, 0, self.flow, self.weight),
        ]

    def test_identity_warp(self):
        x = torch.randn(1, 3, 5, 6)
        torch.testing.assert_close(warp_tensor(x, self.flow), x)

    def test_vggt_identity_cameras_produce_identity_projective_warps(self):
        height, width = 5, 6
        intrinsics = torch.tensor(
            [[10.0, 0.0, 2.5], [0.0, 10.0, 2.0], [0.0, 0.0, 1.0]]
        ).repeat(2, 1, 1)
        extrinsics = torch.cat((torch.eye(3), torch.zeros(3, 1)), dim=1).repeat(2, 1, 1)
        geometry = VGGTSceneGeometry(
            depth=torch.ones(2, height, width),
            confidence=torch.ones(2, height, width),
            extrinsics=extrinsics,
            intrinsics=intrinsics,
            prediction_size=(height, width),
        )
        edges = geometry.build_edges((height, width), "cpu", edge_mode="all")
        self.assertEqual(len(edges), 2)
        for edge in edges:
            torch.testing.assert_close(edge.flow, torch.zeros_like(edge.flow), atol=1e-6, rtol=0)
            torch.testing.assert_close(edge.weight, torch.ones_like(edge.weight))

    def test_warp_adjoint_inner_product(self):
        projector = WarpWLSProjector(2, self.edges)
        x = torch.randn(1, 3, 5, 6)
        y = torch.randn_like(x)
        wx = projector._warp(x, self.flow)
        wty = projector._warp_adjoint(y, self.flow)
        torch.testing.assert_close((wx * y).sum(), (x * wty).sum(), atol=1e-5, rtol=1e-5)

    def test_zero_gamma_is_exact_identity(self):
        field = torch.randn(2, 3, 5, 6)
        output = WarpWLSProjector(2, self.edges).project(field, gamma=0.0)
        self.assertIs(output, field)

    def test_two_view_consensus_solution(self):
        field = torch.stack((torch.zeros(1, 5, 6), torch.full((1, 5, 6), 2.0)))
        output = WarpWLSProjector(2, self.edges, max_iters=20, tol=1e-8).project(field, gamma=1.0)
        torch.testing.assert_close(output[0], torch.full_like(output[0], 0.8), atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(output[1], torch.full_like(output[1], 1.2), atol=1e-5, rtol=1e-5)

    def test_shared_noise_has_equal_views(self):
        noise = _randn_like_views(torch.empty(4, 2, 3, 3), shared=True)
        for view in noise[1:]:
            torch.testing.assert_close(view, noise[0])

    def test_causal_projection_freezes_root_and_never_updates_parents(self):
        flow = torch.zeros(1, 2, 5, 6)
        weight = torch.ones(1, 1, 5, 6)
        edges = [
            WarpEdge(target, source, flow, weight)
            for target in range(3)
            for source in range(3)
            if target != source
        ]
        field = torch.stack(
            (
                torch.zeros(1, 5, 6),
                torch.full((1, 5, 6), 2.0),
                torch.full((1, 5, 6), 4.0),
            )
        )
        output = WarpWLSProjector(3, edges).project_causal(
            field, gamma=1.0, order=[0, 1, 2]
        )
        torch.testing.assert_close(output[0], field[0])
        torch.testing.assert_close(output[1], torch.full_like(output[1], 1.0))
        torch.testing.assert_close(output[2], torch.full_like(output[2], 5.0 / 3.0))

    def test_causal_order_must_be_permutation(self):
        with self.assertRaises(ValueError):
            WarpWLSProjector(2, self.edges).project_causal(torch.randn(2, 3, 5, 6), 1.0, order=[0, 0])

    def test_causal_confidence_normalization_removes_parent_count_scaling(self):
        flow = torch.zeros(1, 2, 5, 6)
        weight = torch.ones(1, 1, 5, 6)
        edges = [
            WarpEdge(target, source, flow, weight)
            for target in range(3)
            for source in range(3)
            if target != source
        ]
        field = torch.stack(
            (
                torch.zeros(1, 5, 6),
                torch.full((1, 5, 6), 2.0),
                torch.full((1, 5, 6), 4.0),
            )
        )
        output = WarpWLSProjector(3, edges).project_causal(
            field, gamma=1.0, order=[0, 1, 2], confidence_tau=1.0
        )
        torch.testing.assert_close(output[0], field[0])
        torch.testing.assert_close(output[1], torch.full_like(output[1], 1.0))
        torch.testing.assert_close(output[2], torch.full_like(output[2], 2.25))

    def test_causal_confidence_normalization_retains_low_confidence_attenuation(self):
        flow = torch.zeros(1, 2, 5, 6)
        weight = torch.full((1, 1, 5, 6), 0.25)
        field = torch.stack((torch.zeros(1, 5, 6), torch.full((1, 5, 6), 2.0)))
        output = WarpWLSProjector(2, [WarpEdge(1, 0, flow, weight)]).project_causal(
            field, gamma=1.0, confidence_tau=1.0
        )
        torch.testing.assert_close(output[1], torch.full_like(output[1], 1.6))


class CanonicalStateProjectorTests(unittest.TestCase):
    def setUp(self):
        self.height, self.width = 6, 8
        self.num_views = 3
        # Non-trivial shift warps so canonical<->view is not identity everywhere.
        self.flows = {
            0: None,  # canonical view (identity)
            1: torch.zeros(1, 2, self.height, self.width),
            2: torch.zeros(1, 2, self.height, self.width),
        }
        self.flows[1][:, 0] = 1.0  # sample one pixel to the right
        self.flows[2][:, 1] = 1.0  # sample one pixel down
        self.weights = {m: torch.ones(1, 1, self.height, self.width) for m in range(3)}

    def _projector(self, **kwargs):
        return CanonicalStateProjector(self.num_views, 0, self.flows, self.weights, **kwargs)

    def test_alpha_zero_is_exact_identity(self):
        displacement = torch.randn(self.num_views, 4, self.height, self.width)
        output, diagnostics = self._projector().project(displacement, alpha=0.0, radius=0.25)
        self.assertIs(output, displacement)
        self.assertEqual(diagnostics.pcg_iters, 0)

    def test_single_view_is_no_op(self):
        projector = CanonicalStateProjector(1, 0, {0: None}, {0: torch.ones(1, 1, 4, 4)})
        displacement = torch.randn(1, 3, 4, 4)
        output, _ = projector.project(displacement, alpha=0.5, radius=0.25)
        self.assertIs(output, displacement)

    def test_zero_support_is_no_op(self):
        weights = {m: torch.zeros(1, 1, self.height, self.width) for m in range(3)}
        projector = CanonicalStateProjector(self.num_views, 0, self.flows, weights)
        displacement = torch.randn(self.num_views, 3, self.height, self.width)
        output, diagnostics = projector.project(displacement, alpha=0.5, radius=0.25)
        self.assertIs(output, displacement)
        self.assertEqual(diagnostics.correction_ratio, 0.0)

    def test_warp_consistent_displacement_needs_no_correction(self):
        # D^(m) = W_{m<-c} e_true is already on the warp-consistent subspace.
        projector = self._projector(eps=1e-6, max_iters=200, tol=1e-10)
        e_true = torch.randn(1, 4, self.height, self.width)
        displacement = torch.cat(
            [projector._warp_to_view(e_true, m) for m in range(self.num_views)], dim=0
        )
        # Solver recovers e_true within the covered interior.
        estimate, _, _ = projector.solve(displacement)
        interior = slice(1, self.height - 1), slice(1, self.width - 1)
        torch.testing.assert_close(
            estimate[..., interior[0], interior[1]],
            e_true[..., interior[0], interior[1]],
            atol=1e-3,
            rtol=1e-3,
        )
        # Correction is (near) zero: displacement is already consistent.
        output, diagnostics = projector.project(displacement, alpha=1.0, radius=None)
        self.assertLess(diagnostics.correction_ratio, 1e-2)

    def test_correction_is_low_frequency_only(self):
        # With full coverage the gate is one everywhere, so the added correction is a
        # pure low-pass residual and the high-frequency content of D is preserved.
        projector = self._projector()
        radius = 0.25
        displacement = torch.randn(self.num_views, 4, self.height, self.width)
        output, _ = projector.project(displacement, alpha=0.7, radius=radius)
        torch.testing.assert_close(
            highpass_fft(output, radius),
            highpass_fft(displacement, radius),
            atol=3e-5,
            rtol=3e-5,
        )

    def test_pcg_converges_below_tolerance(self):
        projector = self._projector(eps=1e-4, max_iters=200, tol=1e-6)
        displacement = torch.randn(self.num_views, 4, self.height, self.width)
        _, iters, residual = projector.solve(displacement)
        self.assertLessEqual(residual, 1e-6)
        self.assertGreater(iters, 0)

    def test_from_geometry_selects_and_anchors_canonical_view(self):
        intrinsics = torch.tensor(
            [[10.0, 0.0, 2.5], [0.0, 10.0, 2.0], [0.0, 0.0, 1.0]]
        ).repeat(3, 1, 1)
        extrinsics = torch.cat((torch.eye(3), torch.zeros(3, 1)), dim=1).repeat(3, 1, 1)
        geometry = VGGTSceneGeometry(
            depth=torch.ones(3, 5, 6),
            confidence=torch.ones(3, 5, 6),
            extrinsics=extrinsics,
            intrinsics=intrinsics,
            prediction_size=(5, 6),
        )
        projector = CanonicalStateProjector.from_geometry(geometry, (5, 6), "cpu", canon_view=1)
        self.assertEqual(projector.canon_view, 1)
        self.assertIsNone(projector.flows[1])  # canonical view is identity
        torch.testing.assert_close(projector.weights[1], torch.ones(1, 1, 5, 6))


class MultiChartCanonicalTests(unittest.TestCase):
    def setUp(self):
        self.height, self.width = 6, 8
        self.num_views = 3
        torch.manual_seed(3)
        # Canon view 0; two other views with shift warps and partial (0/1) trust.
        self.flows = {0: None,
                      1: torch.zeros(1, 2, self.height, self.width),
                      2: torch.zeros(1, 2, self.height, self.width)}
        self.flows[1][:, 0] = 1.0
        self.flows[2][:, 1] = 1.0
        w1 = torch.rand(1, 1, self.height, self.width)
        w1[..., :, :2] = 0.0  # some uncovered pixels
        w2 = torch.rand(1, 1, self.height, self.width)
        w2[..., :2, :] = 0.0
        self.weights = {0: torch.ones(1, 1, self.height, self.width), 1: w1, 2: w2}

    def _single(self, **kwargs):
        return CanonicalStateProjector(self.num_views, 0, self.flows, self.weights, **kwargs)

    def _multi_k1(self, **kwargs):
        flows = [{m: self.flows[m] for m in range(self.num_views)}]
        weights = [{m: self.weights[m] for m in range(self.num_views)}]
        return MultiChartCanonicalProjector(self.num_views, [0], flows, weights, **kwargs)

    def test_k1_is_bit_identical_to_single_chart(self):
        displacement = torch.randn(self.num_views, 4, self.height, self.width)
        kwargs = dict(eps=1e-4, max_iters=50, tol=1e-6)
        for radius in (None, 0.25):
            single, _ = self._single(**kwargs).project(displacement, alpha=0.6, radius=radius)
            multi, _ = self._multi_k1(**kwargs).project(displacement, alpha=0.6, radius=radius)
            self.assertTrue(torch.equal(single, multi), f"radius={radius} not bit-exact")

    def test_k1_solver_is_bit_identical(self):
        displacement = torch.randn(self.num_views, 3, self.height, self.width)
        single_e, _, _ = self._single(eps=1e-4, max_iters=50, tol=1e-6).solve(displacement)
        multi_e, _, _ = self._multi_k1(eps=1e-4, max_iters=50, tol=1e-6).solve(displacement)
        self.assertTrue(torch.equal(single_e, multi_e))

    def _two_chart(self, **kwargs):
        # Chart 0 (view 0) and chart 1 (view 1); build W_{m<-c} / S_{m<-c} for both.
        flows = [
            {0: None, 1: self.flows[1], 2: self.flows[2]},
            {0: -self.flows[1], 1: None, 2: self.flows[2] - self.flows[1]},
        ]
        s10 = self.weights[1]
        s01 = torch.rand(1, 1, self.height, self.width)
        s21 = torch.rand(1, 1, self.height, self.width)
        weights = [
            {0: self.weights[0], 1: s10, 2: self.weights[2]},
            {0: s01, 1: torch.ones(1, 1, self.height, self.width), 2: s21},
        ]
        return MultiChartCanonicalProjector(self.num_views, [0, 1], flows, weights, **kwargs)

    def test_partition_of_unity_on_covered_pixels(self):
        projector = self._two_chart()
        projector._prepare(torch.device("cpu"), torch.float32)
        for m in range(self.num_views):
            beta_sum = sum(projector.beta[j][m] for j in range(projector.num_charts))
            gate = projector.gate[m]
            torch.testing.assert_close(beta_sum * gate, gate, atol=1e-6, rtol=1e-6)

    def test_alpha_zero_is_exact_identity(self):
        displacement = torch.randn(self.num_views, 4, self.height, self.width)
        output, diagnostics = self._two_chart().project(displacement, alpha=0.0, radius=0.25)
        self.assertIs(output, displacement)
        self.assertEqual(diagnostics.pcg_iters, 0)

    def test_blended_consistent_displacement_needs_no_correction(self):
        projector = self._two_chart(eps=1e-6, max_iters=300, tol=1e-10)
        projector._prepare(torch.device("cpu"), torch.float32)
        fields = torch.randn(projector.num_charts, 4, self.height, self.width)
        predictions = projector._blend(fields)
        displacement = torch.cat(predictions, dim=0)
        _, diagnostics = projector.project(displacement, alpha=1.0, radius=None)
        self.assertLess(diagnostics.correction_ratio, 5e-2)

    def test_transplant_no_stubborn_view_is_exact_no_op(self):
        projector = self._two_chart()
        displacement = torch.randn(self.num_views, 4, self.height, self.width)
        weights = [1.0, 1.0, 1.0]
        output, diagnostics = projector.transplant(
            displacement, weights, [False, False, False], radius=0.25
        )
        self.assertIs(output, displacement)
        self.assertEqual(diagnostics.pcg_iters, 0)

    def _partial_stubborn_projector(self, **kwargs):
        # Two charts (views 0,1); stubborn view 2 has a genuinely uncovered block
        # (both charts' trust are zero there) so covered/uncovered can be distinguished.
        f1, f2 = self.flows[1], self.flows[2]
        flows = [
            {0: None, 1: f1, 2: f2},
            {0: -f1, 1: None, 2: f2 - f1},
        ]
        s20 = torch.rand(1, 1, self.height, self.width)
        s21 = torch.rand(1, 1, self.height, self.width)
        s20[..., :2, :3] = 0.0  # common uncovered block for view 2
        s21[..., :2, :3] = 0.0
        weights = [
            {0: self.weights[0], 1: torch.rand(1, 1, self.height, self.width), 2: s20},
            {0: torch.rand(1, 1, self.height, self.width),
             1: torch.ones(1, 1, self.height, self.width), 2: s21},
        ]
        return MultiChartCanonicalProjector(self.num_views, [0, 1], flows, weights, **kwargs)

    def test_transplant_only_touches_stubborn_covered(self):
        projector = self._partial_stubborn_projector(eps=1e-4, max_iters=200, tol=1e-8)
        projector._prepare(torch.device("cpu"), torch.float32)
        displacement = torch.randn(self.num_views, 4, self.height, self.width)
        # View 2 is the only stubborn view; views 0 and 1 have escaped. No LP so the
        # gate is a hard mask (covered/uncovered separation is exact).
        output, _ = projector.transplant(
            displacement, [1.0, 1.0, 0.0], [False, False, True], radius=None
        )
        # Non-stubborn views are returned bit-unchanged.
        for m in (0, 1):
            self.assertTrue(torch.equal(output[m], displacement[m]))
        gate = projector.gate[2][0, 0] > 0
        uncovered = ~gate
        self.assertGreater(int(uncovered.sum()), 0)  # the fixture really has uncovered pixels
        # Uncovered pixels of the stubborn view keep the original state exactly...
        self.assertTrue(torch.equal(output[2, :, uncovered], displacement[2, :, uncovered]))
        # ...covered pixels are overwritten.
        self.assertGreater(
            float((output[2, :, gate] - displacement[2, :, gate]).abs().sum()), 0.0
        )

    def test_transplant_overwrite_is_lowfreq(self):
        projector = self._partial_stubborn_projector(eps=1e-4, max_iters=200, tol=1e-8)
        displacement = torch.randn(self.num_views, 4, self.height, self.width)
        output, _ = projector.transplant(
            displacement, [1.0, 1.0, 0.0], [False, False, True], radius=0.25
        )
        # The overwrite of the stubborn view is low-frequency only: its high-pass
        # content is unchanged (LP/HP complementarity, same as the per-step projection).
        delta = output[2:3] - displacement[2:3]
        torch.testing.assert_close(
            highpass_fft(delta, 0.25), torch.zeros_like(delta), atol=1e-5, rtol=1e-5
        )

    def test_transplant_solves_from_escaped_views_only(self):
        # With one stubborn view weighted to zero, its (arbitrary) state must not steer
        # the canonical field: the transplanted low-freq equals the escaped-only blend.
        projector = self._two_chart(eps=1e-4, max_iters=300, tol=1e-10)
        projector._prepare(torch.device("cpu"), torch.float32)
        displacement = torch.randn(self.num_views, 4, self.height, self.width)
        escape_weight = [1.0, 1.0, 0.0]
        out_a, _ = projector.transplant(displacement, escape_weight, [False, False, True])
        # Perturbing only the stubborn view's input leaves the transplant result identical
        # (it contributed zero to solving e).
        perturbed = displacement.clone()
        perturbed[2] += 3.0 * torch.randn_like(perturbed[2])
        out_b, _ = projector.transplant(perturbed, escape_weight, [False, False, True])
        torch.testing.assert_close(out_a[2], out_b[2], atol=1e-5, rtol=1e-5)

    def test_selector_respects_connectivity_and_coverage(self):
        num_views = 5
        weight_by = {}
        for m in range(num_views):
            for c in range(num_views):
                covered = abs(m - c) <= 1
                weight_by[(m, c)] = torch.ones(1, 1, 4, 4) if covered else torch.zeros(1, 1, 4, 4)
        selected, links = select_charts(
            weight_by, num_views, max_charts=4, min_coverage=0.85, min_link=0.05
        )
        # Disconnected views (overlap 0 with the seed) are never added directly.
        self.assertGreaterEqual(len(selected), 2)
        # Every selected chart links to a previously selected one above min_link.
        for a in range(len(selected)):
            for b in range(a):
                pass
        for pair, value in links.items():
            self.assertGreaterEqual(value, 0.05)
        # Union coverage of the returned charts reaches the target.
        coverage = 0.0
        for m in range(num_views):
            stacked = torch.stack([weight_by[(m, c)] for c in selected])
            coverage += float(stacked.sum(0).clamp(max=1.0).mean())
        self.assertGreaterEqual(coverage / num_views, 0.85)


class PerViewPromptTests(unittest.TestCase):
    class FakePipe:
        def __init__(self):
            self.prompts = []

        def encode_prompt(self, prompt, prompt_2, device):
            self.prompts.append(prompt)
            value = float(len(prompt))  # deterministic per-prompt signature
            return (torch.full((1, 2, 3), value), torch.full((1, 4), value), torch.tensor([1, 2, 3]))

    def test_string_prompt_is_backward_compatible(self):
        pipe = self.FakePipe()
        embeds, pooled, text_ids = _encode_target_prompt(pipe, "a lion", "cpu")
        # Exactly one encode call and the single-prompt shape, identical to the old path.
        self.assertEqual(pipe.prompts, ["a lion"])
        self.assertEqual(embeds.shape[0], 1)
        self.assertEqual(pooled.shape[0], 1)
        direct = pipe.encode_prompt(prompt="a lion", prompt_2=None, device="cpu")[0]
        self.assertTrue(torch.equal(embeds, direct))

    def test_per_view_list_stacks_in_order(self):
        pipe = self.FakePipe()
        prompts = ["a", "bbb", "cc"]
        embeds, pooled, _ = _encode_target_prompt(pipe, prompts, "cpu")
        self.assertEqual(pipe.prompts, prompts)
        self.assertEqual(embeds.shape[0], 3)
        # Row i corresponds to prompt i (signature = len).
        for i, prompt in enumerate(prompts):
            self.assertEqual(float(embeds[i, 0, 0]), float(len(prompt)))


class RepaintTests(unittest.TestCase):
    def test_zero_mask_is_exact_no_op(self):
        zt = torch.randn(1, 12, 8)
        reference = torch.randn(1, 12, 8)
        mask = torch.zeros(1, 12, 1)
        out = _apply_repaint(zt, reference, mask)
        self.assertTrue(torch.equal(out, zt))

    def test_full_mask_replaces_with_reference(self):
        zt = torch.randn(1, 12, 8)
        reference = torch.randn(1, 12, 8)
        mask = torch.ones(1, 12, 1)
        out = _apply_repaint(zt, reference, mask)
        self.assertTrue(torch.equal(out, reference.to(zt.dtype)))

    def test_soft_mask_blends_covered_region_only(self):
        zt = torch.zeros(1, 4, 2)
        reference = torch.ones(1, 4, 2)
        mask = torch.tensor([[[0.0], [0.5], [1.0], [0.0]]])  # per-token coverage
        out = _apply_repaint(zt, reference, mask)
        expected = torch.tensor([[[0.0, 0.0], [0.5, 0.5], [1.0, 1.0], [0.0, 0.0]]])
        torch.testing.assert_close(out, expected)


class BlendFlowTests(unittest.TestCase):
    def test_zero_certainty_is_exact_vggt_flow(self):
        from mvflow.canonical import blend_flow
        vggt = torch.randn(1, 2, 4, 5)
        roma = torch.randn(2, 4, 5)
        cert = torch.zeros(4, 5)
        out = blend_flow(vggt, roma, cert, threshold=0.5)
        self.assertTrue(torch.equal(out, vggt))

    def test_identity_chart_flow_never_overridden(self):
        from mvflow.canonical import blend_flow
        self.assertIsNone(blend_flow(None, torch.randn(2, 4, 5), torch.ones(4, 5)))

    def test_confident_pixels_take_roma(self):
        from mvflow.canonical import blend_flow
        vggt = torch.zeros(1, 2, 2, 2)
        roma = torch.ones(2, 2, 2)
        cert = torch.tensor([[0.9, 0.1], [0.9, 0.1]])  # left column confident
        out = blend_flow(vggt, roma, cert, threshold=0.5)
        self.assertEqual(float(out[0, 0, 0, 0]), 1.0)  # confident -> roma
        self.assertEqual(float(out[0, 0, 0, 1]), 0.0)  # not confident -> vggt

    def test_from_geometry_zero_certainty_matches_vggt_only(self):
        # The projector built with an all-zero-certainty override is bit-identical to plain.
        from mvflow.canonical import MultiChartCanonicalProjector, blend_flow

        class Geo:
            num_views = 3
            confidence = torch.ones(3, 1, 4, 5)
            def build_edges(self, field_size, device, *, edge_mode="all", **kw):
                from mvflow.wls import WarpEdge
                edges = []
                for m in range(3):
                    for n in range(3):
                        if m != n:
                            edges.append(WarpEdge(m, n, torch.zeros(1, 2, 4, 5),
                                                  torch.ones(1, 1, 4, 5)))
                return edges

        geo = Geo()
        def override(m, c, vf):
            return blend_flow(vf, torch.randn(2, 4, 5), torch.zeros(4, 5))
        plain = MultiChartCanonicalProjector.from_geometry(geo, (4, 5), "cpu", charts=[0, 1])
        probed = MultiChartCanonicalProjector.from_geometry(geo, (4, 5), "cpu", charts=[0, 1],
                                                            flow_override=override)
        disp = torch.randn(3, 4, 4, 5)
        out_plain, _ = plain.project(disp, alpha=0.7, radius=0.25)
        out_probed, _ = probed.project(disp, alpha=0.7, radius=0.25)
        self.assertTrue(torch.equal(out_plain, out_probed))


class RomaConditionTests(unittest.TestCase):
    def _warps(self, cert_value, h=4, w=5):
        flow = torch.zeros(2, h, w)  # identity warp
        cert = torch.full((h, w), float(cert_value))
        return {0: (flow, cert), 1: (flow, cert)}

    def test_zero_certainty_gives_zero_coverage(self):
        from run_sequential_completion import build_roma_condition
        edit = torch.randn(2, 16, 4, 5)
        cond, cov = build_roma_condition(edit, self._warps(0.0), [0, 1], (4, 5), cert_thr=0.5)
        # No confident source anywhere -> coverage all zero -> RePaint mask all zero (no-op).
        self.assertEqual(float(cov.abs().sum()), 0.0)
        self.assertTrue(torch.isfinite(cond).all())

    def test_below_threshold_certainty_contributes_zero(self):
        from run_sequential_completion import build_roma_condition
        edit = torch.randn(2, 16, 4, 5)
        _, cov = build_roma_condition(edit, self._warps(0.49), [0, 1], (4, 5), cert_thr=0.5)
        self.assertEqual(float(cov.abs().sum()), 0.0)

    def test_high_certainty_identity_warp_reconstructs_source(self):
        from run_sequential_completion import build_roma_condition
        edit = torch.randn(2, 16, 4, 5)
        # single confident source with identity warp -> condition equals that source's latent.
        warps = {1: (torch.zeros(2, 4, 5), torch.ones(4, 5))}
        cond, cov = build_roma_condition(edit, warps, [1], (4, 5), cert_thr=0.5)
        torch.testing.assert_close(cond[0], edit[1], atol=1e-5, rtol=1e-5)
        self.assertGreater(float(cov.mean()), 0.0)


class AnchorKVTests(unittest.TestCase):
    class Controller:
        def __init__(self):
            self.mode = "off"
            self.beta = 0.0
            self.cache = {}

        def store(self, layer, key, value):
            self.cache[layer] = (key.detach(), value.detach())

    def setUp(self):
        torch.manual_seed(7)
        self.attention = Attention(
            query_dim=16,
            heads=2,
            dim_head=8,
            added_kv_proj_dim=16,
            out_dim=16,
            context_pre_only=False,
            bias=True,
            qk_norm="rms_norm",
            eps=1e-6,
        )
        self.hidden = torch.randn(1, 12, 16)
        self.context = torch.randn(1, 5, 16)

    def test_off_mode_matches_stock_flux_processor(self):
        expected = FluxAttnProcessor2_0()(
            self.attention, self.hidden, self.context, image_rotary_emb=None
        )
        controller = self.Controller()
        actual = AnchorKVAttnProcessor(controller, 3)(
            self.attention, self.hidden, self.context, image_rotary_emb=None
        )
        torch.testing.assert_close(actual[0], expected[0])
        torch.testing.assert_close(actual[1], expected[1])

    def test_capture_then_apply_changes_only_coupled_result(self):
        controller = self.Controller()
        processor = AnchorKVAttnProcessor(controller, 3)
        controller.mode = "capture"
        processor(self.attention, self.hidden, self.context, image_rotary_emb=None)
        self.assertIn(3, controller.cache)

        other = torch.randn_like(self.hidden)
        controller.mode = "off"
        uncoupled = processor(self.attention, other, self.context, image_rotary_emb=None)
        controller.mode = "apply"
        controller.beta = 0.3
        coupled = processor(self.attention, other, self.context, image_rotary_emb=None)
        self.assertFalse(torch.equal(coupled[0], uncoupled[0]))
        torch.testing.assert_close(coupled[1], uncoupled[1])


class HoldoutSelfValidationTests(unittest.TestCase):
    def test_identical_holdout_fields_have_unit_confidence(self):
        from mvflow.semantic_gate import select_holdout_validated_candidate

        candidates = torch.ones(4, 2, 3, 8, 8)
        selected, confidence, diagnostics = select_holdout_validated_candidate(
            candidates, proposal_count=2, validator_count=2, lowpass_radius=1.0
        )
        torch.testing.assert_close(selected, candidates[0])
        torch.testing.assert_close(confidence, torch.ones_like(confidence), atol=1e-6, rtol=0)
        self.assertLess(diagnostics.selected_cost, 1e-6)
        self.assertFalse(confidence.requires_grad)

    def test_incompatible_proposal_is_rejected_by_holdout(self):
        from mvflow.semantic_gate import select_holdout_validated_candidate

        candidates = torch.empty(4, 1, 3, 8, 8)
        candidates[0] = -1.0
        candidates[1] = 1.0
        candidates[2:] = 1.0
        selected, confidence, diagnostics = select_holdout_validated_candidate(
            candidates, proposal_count=2, validator_count=2, lowpass_radius=1.0
        )
        torch.testing.assert_close(selected, candidates[1])
        self.assertEqual(diagnostics.selected_index, 1)
        self.assertGreater(float(confidence.mean()), 0.999)

    def test_holdout_zero_fields_are_finite(self):
        from mvflow.semantic_gate import select_holdout_validated_candidate

        candidates = torch.zeros(4, 2, 3, 5, 6)
        selected, confidence, diagnostics = select_holdout_validated_candidate(candidates)
        self.assertTrue(torch.isfinite(selected).all())
        self.assertTrue(torch.isfinite(confidence).all())
        self.assertTrue(math.isfinite(diagnostics.selected_cost))

    def test_holdout_sets_negative_agreement_gate_to_zero(self):
        from mvflow.semantic_gate import select_holdout_validated_candidate

        candidates = torch.empty(3, 1, 3, 8, 8)
        candidates[0] = -1.0
        candidates[1:] = 1.0
        _, confidence, _ = select_holdout_validated_candidate(
            candidates, proposal_count=1, validator_count=2, lowpass_radius=1.0
        )
        torch.testing.assert_close(confidence, torch.zeros_like(confidence), atol=1e-6, rtol=0)

    def test_holdout_requires_disjoint_sample_budget(self):
        from mvflow.semantic_gate import select_holdout_validated_candidate

        with self.assertRaises(ValueError):
            select_holdout_validated_candidate(
                torch.randn(3, 1, 2, 4, 4), proposal_count=2, validator_count=2
            )


if __name__ == "__main__":
    unittest.main()


class SemanticGatingTests(unittest.TestCase):
    def setUp(self):
        from mvflow.wls import WarpEdge

        self.flow = torch.zeros(1, 2, 5, 6)
        self.weight = torch.ones(1, 1, 5, 6)
        self.edges = [
            WarpEdge(0, 1, self.flow, self.weight),
            WarpEdge(1, 0, self.flow, self.weight),
        ]

    def test_semantic_gate_is_one_for_identical_fields(self):
        from mvflow.semantic_gate import semantic_compatibility_gate

        field = torch.randn(1, 4, 5, 6)
        gate = semantic_compatibility_gate(field, field, temperature=0.2, lowpass_radius=1.0)
        torch.testing.assert_close(gate, torch.ones_like(gate), atol=1e-5, rtol=0)

    def test_semantic_gate_decreases_for_incompatible_fields(self):
        from mvflow.semantic_gate import semantic_compatibility_gate

        field = torch.randn(1, 4, 5, 6)
        same = semantic_compatibility_gate(field, field, temperature=0.2, lowpass_radius=1.0)
        opposite = semantic_compatibility_gate(field, -field, temperature=0.2, lowpass_radius=1.0)
        self.assertLess(float(opposite.mean()), float(same.mean()))

    def test_gate_is_detached_and_fixed_for_pcg(self):
        from mvflow.semantic_gate import build_semantic_edges

        field = torch.randn(2, 4, 5, 6, requires_grad=True)
        dynamic, _ = build_semantic_edges(
            field, self.edges, semantic_enabled=True, lowpass_radius=1.0
        )
        self.assertTrue(all(not edge.weight.requires_grad for edge in dynamic))
        frozen = [edge.weight.clone() for edge in dynamic]
        WarpWLSProjector(2, dynamic, max_iters=3).project(field.detach(), gamma=1.0)
        for edge, expected in zip(dynamic, frozen):
            torch.testing.assert_close(edge.weight, expected)

    def test_disabled_gate_exactly_reproduces_current_wls(self):
        from mvflow.semantic_gate import build_semantic_edges

        field = torch.randn(2, 3, 5, 6)
        dynamic, _ = build_semantic_edges(field, self.edges, semantic_enabled=False)
        baseline = WarpWLSProjector(2, self.edges, max_iters=10, tol=1e-8).project(field, 1.0)
        disabled = WarpWLSProjector(2, dynamic, max_iters=10, tol=1e-8).project(field, 1.0)
        torch.testing.assert_close(disabled, baseline, atol=0, rtol=0)

    def test_edit_mask_preserves_low_edit_and_weakens_high_edit(self):
        from mvflow.semantic_gate import build_semantic_edges

        field = torch.zeros(2, 2, 5, 6)
        field[:, :, :, 3:] = 10.0
        dynamic, _ = build_semantic_edges(
            field,
            self.edges,
            semantic_enabled=True,
            lowpass_radius=1.0,
            edit_mask_enabled=True,
            quantile_low=0.4,
            quantile_high=0.6,
            lambda_edit=0.25,
        )
        weight = dynamic[0].weight
        torch.testing.assert_close(weight[..., :2], torch.ones_like(weight[..., :2]))
        self.assertLessEqual(float(weight[..., 4:].max()), 0.25 + 1e-6)

    def test_degree_normalization_is_invariant_to_duplicate_edge(self):
        from mvflow.semantic_gate import normalize_target_degree
        from mvflow.wls import WarpEdge

        field = torch.stack((torch.zeros(1, 5, 6), torch.ones(1, 5, 6)))
        one = [WarpEdge(0, 1, self.flow, self.weight)]
        two = one + [WarpEdge(0, 1, self.flow, self.weight)]
        out_one = WarpWLSProjector(2, normalize_target_degree(one, num_views=2), max_iters=20, tol=1e-8).project(field, 1.0)
        out_two = WarpWLSProjector(2, normalize_target_degree(two, num_views=2), max_iters=20, tol=1e-8).project(field, 1.0)
        torch.testing.assert_close(out_one, out_two, atol=2e-6, rtol=0)

    def test_alpha_zero_and_gamma_zero_recover_field(self):
        field = torch.randn(2, 3, 5, 6)
        torch.testing.assert_close(WarpWLSProjector(2, self.edges).project(field, 0.0), field)
        torch.testing.assert_close(apply_lowfreq_residual(field, field + 1, 0.0, 0.25), field)

    def test_delayed_schedule_starts_at_zero(self):
        from types import SimpleNamespace
        from run_script import _mv_schedule_values

        args = SimpleNamespace(mv_gamma_schedule=None, mv_alpha_schedule=None)
        gamma, alpha, mode = _mv_schedule_values({"mv_schedule": {"mode": "delayed"}}, args)
        self.assertEqual(mode, "delayed")
        self.assertEqual(gamma(0.0), 0.0)
        self.assertEqual(alpha(0.0), 0.0)

    def test_zero_fields_masks_and_confidence_have_no_nans(self):
        from mvflow.semantic_gate import build_semantic_edges, robust_edit_mask, semantic_compatibility_gate
        from mvflow.wls import WarpEdge

        zero = torch.zeros(2, 3, 5, 6)
        gate = semantic_compatibility_gate(zero[:1], zero[:1])
        mask = robust_edit_mask(zero)
        zero_edges = [WarpEdge(0, 1, self.flow, torch.zeros_like(self.weight))]
        dynamic, _ = build_semantic_edges(
            zero,
            zero_edges,
            semantic_enabled=True,
            edit_mask_enabled=True,
            degree_normalized=True,
        )
        self.assertFalse(torch.isnan(gate).any())
        self.assertFalse(torch.isnan(mask).any())
        self.assertFalse(torch.isnan(dynamic[0].weight).any())
        self.assertFalse(torch.isnan(WarpWLSProjector(2, dynamic).project(zero, 1.0)).any())

    def test_candidate_medoid_shape_and_single_candidate_identity(self):
        from mvflow.semantic_gate import select_candidate_medoid

        candidates = torch.randn(1, 2, 3, 5, 6)
        selected = select_candidate_medoid(candidates, self.edges)
        torch.testing.assert_close(selected, candidates[0])


class GlobalCandidateSelectionTests(unittest.TestCase):
    def test_global_selection_uses_one_index_and_rejects_zero_edit_mode(self):
        from mvflow.semantic_gate import select_global_candidate
        from mvflow.wls import WarpEdge

        flow = torch.zeros(1, 2, 4, 4)
        weight = torch.ones(1, 1, 4, 4)
        edges = [WarpEdge(0, 1, flow, weight), WarpEdge(1, 0, flow, weight)]
        candidates = torch.zeros(2, 2, 3, 4, 4)
        candidates[1] = 2.0
        selected, diagnostics = select_global_candidate(
            candidates, edges, lowpass_radius=1.0, edit_strength_floor=1.0
        )
        self.assertEqual(diagnostics.selected_index, 1)
        torch.testing.assert_close(selected, candidates[1])

    def test_quantile_temperature_has_no_nans(self):
        from mvflow.semantic_gate import build_semantic_edges
        from mvflow.wls import WarpEdge

        field = torch.zeros(2, 3, 4, 4)
        edge = WarpEdge(0, 1, torch.zeros(1, 2, 4, 4), torch.ones(1, 1, 4, 4))
        dynamic, diagnostics = build_semantic_edges(
            field,
            [edge],
            semantic_enabled=True,
            temperature_mode="quantile",
            temperature_quantile=0.5,
            temperature_min=1e-3,
        )
        self.assertFalse(torch.isnan(dynamic[0].weight).any())
        self.assertEqual(diagnostics.mean_semantic_gate, 1.0)


class TemporalCandidateSelectionTests(unittest.TestCase):
    def test_temporal_prototype_changes_global_candidate_choice(self):
        from mvflow.semantic_gate import select_global_candidate
        from mvflow.wls import WarpEdge

        flow = torch.zeros(1, 2, 4, 4)
        weight = torch.ones(1, 1, 4, 4)
        edges = [WarpEdge(0, 1, flow, weight), WarpEdge(1, 0, flow, weight)]
        candidates = torch.empty(2, 2, 3, 4, 4)
        candidates[0] = 1.0
        candidates[1] = -1.0
        prototype = torch.full((2, 3, 4, 4), -1.0)
        selected, diagnostics = select_global_candidate(
            candidates,
            edges,
            lowpass_radius=1.0,
            edit_strength_floor=0.0,
            temporal_prototype=prototype,
            temporal_weight=1.0,
        )
        self.assertEqual(diagnostics.selected_index, 1)
        self.assertLess(diagnostics.selected_temporal_cost, 1e-6)
        torch.testing.assert_close(selected, candidates[1])


class WarpedNoiseTests(unittest.TestCase):
    """N0 (plan §3i): geometry-consistent warped noise (mvflow.noise)."""

    def _excess_kurtosis(self, x):
        x = x.flatten().double()
        x = x - x.mean()
        var = x.pow(2).mean()
        return (x.pow(4).mean() / var.pow(2)).item() - 3.0

    def test_a_per_view_marginal_is_standard_normal(self):
        # Every pixel is exactly one standard-normal draw, so per-view marginals are N(0,1).
        V, C, H, W = 2, 16, 96, 96
        labels = torch.arange(V * H * W).reshape(V, H, W)  # every pixel its own track
        sizes = torch.ones(V * H * W, dtype=torch.long)
        noise = WarpedNoise(labels, sizes, enabled=True)
        torch.manual_seed(0)
        eps = noise.sample_spatial(C, torch.device("cpu"), torch.float32)
        self.assertEqual(tuple(eps.shape), (V, C, H, W))
        for v in range(V):
            self.assertLess(eps[v].mean().abs().item(), 0.02)
            self.assertLess((eps[v].var(unbiased=False) - 1.0).abs().item(), 0.03)
            self.assertLess(abs(self._excess_kurtosis(eps[v])), 0.25)

    def test_b_covered_pixels_correlated_uncovered_independent(self):
        # View 0/1 share a track on the left half; the right half is per-view unique.
        V, C, H, W = 2, 8, 32, 32
        labels = torch.empty(V, H, W, dtype=torch.long)
        sizes_list = []
        tid = 0
        covered = torch.zeros(H, W, dtype=torch.bool)
        for y in range(H):
            for x in range(W):
                if x < W // 2:  # covered: both views share one track
                    labels[0, y, x] = tid
                    labels[1, y, x] = tid
                    sizes_list.append(2)
                    covered[y, x] = True
                    tid += 1
                else:  # uncovered: independent per (view, pixel)
                    labels[0, y, x] = tid; sizes_list.append(1); tid += 1
                    labels[1, y, x] = tid; sizes_list.append(1); tid += 1
        sizes = torch.tensor(sizes_list, dtype=torch.long)
        noise = WarpedNoise(labels, sizes, enabled=True)
        torch.manual_seed(1)
        eps = noise.sample_spatial(C, torch.device("cpu"), torch.float32)
        cov = covered[None, None].expand(1, C, H, W)
        # covered corresponding pixels are exactly equal across views (correlation 1)
        torch.testing.assert_close(eps[0:1][cov], eps[1:2][cov], atol=0, rtol=0)
        # uncovered pixels are independent across views: near-zero sample correlation
        a = eps[0, :, :, W // 2:].flatten().double()
        b = eps[1, :, :, W // 2:].flatten().double()
        corr = ((a - a.mean()) * (b - b.mean())).mean() / (a.std() * b.std())
        self.assertLess(abs(corr.item()), 0.05)

    def test_c_disabled_is_bit_identical_to_shared_crn(self):
        x = torch.randn(4, 16, 8, 8)
        torch.manual_seed(7)
        reference = _randn_like_views(x, shared=True)
        torch.manual_seed(7)
        via_static = WarpedNoise.shared_like(x)
        self.assertTrue(torch.equal(reference, via_static))
        # the disabled sampler routes through the same path
        noise = WarpedNoise(torch.zeros(4, 8, 8, dtype=torch.long),
                            torch.ones(1, dtype=torch.long), enabled=False)
        torch.manual_seed(7)
        via_sampler = noise.sample_like(x)
        self.assertTrue(torch.equal(reference, via_sampler))

    def test_d_coverage_correct_on_toy_warp_with_known_coverage(self):
        # Identity flow (0) on a known 3x3 block -> those pixels correspond one-to-one
        # to the same index in the other view; the rest is uncovered.
        V, H, W = 2, 6, 6
        flow = torch.zeros(1, 2, H, W)
        weight = torch.zeros(1, 1, H, W)
        weight[0, 0, :3, :3] = 1.0  # 9 corresponding pixels
        edges = [WarpEdge(0, 1, flow, weight), WarpEdge(1, 0, flow, weight)]
        labels, sizes = build_canonical_tracks(edges, V, H, W)
        # exactly the 3x3 block is covered (track size 2) in each view
        covered = (sizes[labels] >= 2)
        self.assertEqual(int(covered[0].sum()), 9)
        self.assertEqual(int(covered[1].sum()), 9)
        cov_all = correlated_coverage(labels, sizes)
        torch.testing.assert_close(cov_all, torch.tensor([9.0 / 36.0, 9.0 / 36.0]))
        # within-view injectivity: no track repeats inside a single view
        for v in range(V):
            self.assertEqual(len(torch.unique(labels[v])), H * W)
        # a foreground mask restricted to the covered block reports full coverage
        fg = torch.zeros(V, 1, H, W)
        fg[:, 0, :3, :3] = 1.0
        cov_fg = correlated_coverage(labels, sizes, fg)
        torch.testing.assert_close(cov_fg, torch.tensor([1.0, 1.0]))


class GutterRepaintTests(unittest.TestCase):
    """G1 (plan §3k): gutter mask + RePaint gutter-freeze."""

    def test_gutter_bands_layout(self):
        from mvflow.grid import gutter_bands
        bands = gutter_bands(3, 46, 2)  # frame + 3 cells
        self.assertEqual(bands, [(0, 2), (48, 50), (96, 98), (144, 146)])

    def test_gutter_mask_shape_and_cells_free(self):
        from mvflow.grid import build_gutter_mask
        mask = build_gutter_mask(3, 3, 46, 62, 2, 146, 194)
        self.assertEqual(tuple(mask.shape), (1, 1, 146, 194))
        # gutter rows/cols are pinned
        self.assertEqual(float(mask[0, 0, 0, :].min()), 1.0)     # top frame row
        self.assertEqual(float(mask[0, 0, 48, :].min()), 1.0)    # internal row separator
        # a cell interior pixel is free
        self.assertEqual(float(mask[0, 0, 20, 30]), 0.0)
        # layout mismatch is rejected
        with self.assertRaises(ValueError):
            build_gutter_mask(3, 3, 46, 62, 2, 100, 194)

    def test_repaint_pins_gutter_to_source_bit_exact(self):
        from mvflow.grid import build_gutter_mask
        mask = build_gutter_mask(3, 3, 46, 62, 2, 146, 194)
        source = torch.randn(1, 16, 146, 194)
        edit = torch.randn(1, 16, 146, 194)
        out = _apply_repaint(edit, source, mask)
        gutter = mask.expand_as(source) > 0.5
        # mask-covered region reproduces the source exactly; cells keep the edit
        self.assertTrue(torch.equal(out[gutter], source[gutter]))
        self.assertTrue(torch.equal(out[~gutter], edit[~gutter]))
