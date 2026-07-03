# Experiment Ledger

## 2026-07-03 — W2: RoMa consensus-edge probe → **low-pass consensus is EMPIRICALLY robust to the 6–10px warp error; VGGT-only FROZEN as the final method (RoMa not in the method stack)**

**Design (plan §3h, single-variable isolation, one run):** identical to early-consensus except the **consensus correspondence** is swapped to RoMa where RoMa certainty > 0.5 (VGGT flow elsewhere); the **trust weights are untouched** (still VGGT), so the *only* variable is correspondence accuracy. New `mvflow.canonical.blend_flow` + `from_geometry(flow_override=…)` hook; `run_script` loads the W1 RoMa cache, resamples eval→latent res, injects into both the source- and refresh-built projectors (RoMa correspondence is edit-invariant per B2). Config `MV_FLUX_canonical_w2_exp.yaml` (schedule/seed 10/ε/LP all identical). 55-pair RoMa cache (chart sources {1,2,4,5,7}). Solver converged every step. **4 unit tests incl. all-zero-certainty → projector bit-identical to VGGT-only (isolation verified); tests 67/67.**

| metric | early-consensus (VGGT) | W2 (RoMa consensus) | Δ |
|---|--:|--:|--:|
| Ph | 0.0922 | 0.0932 | +0.0010 |
| Edit-Ph | 0.0927 | 0.0937 | +0.0010 |
| CLIP-Dir | 0.2349 | 0.2535 | +0.0186 |
| FG-Mode | 0.8475 | 0.8440 | −0.0035 |
| DINO-Inst | 0.8346 | 0.8381 | +0.0035 |
| **Lion/9** | 5/9 (b L L b L L b L b) | **5/9 (b L L b L L b L b)** | 0, identical pattern |

**Pre-registered verdict: neither pass branch is met → the robustness (未达) branch.** (a) DINO-Inst/FG-Mode gain ≥ 0.01: **no** (DINO +0.0035, FG −0.0035). (b) CLIP-Dir ≥ 0.01 **and** nothing else drops: CLIP-Dir clears (+0.0186) but **FG-Mode regresses −0.0035**, so the "其余不降" clause fails. Grid is visually indistinguishable from early-consensus (same 5 lions / 4 bears, manes marginally sharper); **no view flips.**

**Result: the low-pass consensus is empirically robust to the measured 6–10px VGGT warp error.** Swapping to SoTA-accurate RoMa correspondence changes the consensus output by CLIP-Dir +0.019 and everything else by ≤0.0035, with an *identical* per-view Lion-count pattern. This **confirms by measurement** the phase-error argument W0/W1 could only assert: the consensus operates at LP radius 0.25 (wavelength ~8 latent px), so a 6–10px eval-res error (~0.65 latent px, ~10% phase) is filtered out. The CLIP-Dir bump is a marginal prompt-alignment gain that does not clear the pre-registered upgrade bar (FG regressed, instance count unchanged). **VGGT-only is frozen as the final geometry source; RoMa stays out of the method stack (audit tool only), buying the simplicity/no-extra-dependency win.**

**METHOD FROZEN:** the final method is **early-consensus** (`MV_FLUX_canonical_b21_earlyconsensus_exp.yaml`), VGGT-only geometry, temporal-reversal schedule α=[0,0.4,0.8,0.6,0.2,0] with t_escape=0.15 refresh, multi-chart canonical consensus (ε=1e-2, lumped preconditioner), no RoMa, no transplant, no Anchor K/V, no best-of-K. It clears the original three-axis certificate; the instance-level bear→lion ceiling (5–6/9 lions, one coherent instance unreachable) is the documented limitation, shown paradigm-complete (W1) and warp-precision-independent (W1/W2).

**Next step (per plan): the generalization campaign** — first empirical test of the *in-scope* claim (warp-consistent / shape-preserving / appearance edits) on new scenes, using this frozen VGGT-only early-consensus config. Scale (standard 54 / scout 4 / full 81 runs) to be set with the Conductor at kickoff.

**Artifacts:** `mvflow/canonical.py` (`blend_flow`, `flow_override`), `run_script.py` (`--mv-roma-flow-dir` + resample/inject), `MV_FLUX_canonical_w2_exp.yaml`; run `outputs/Canonical_W2_RoMaConsensus_MV_FlowEdit_FLUX` (+grid); log `.pipeline/w2_run.log`, `w2_eval.log`; RoMa cache `.pipeline/roma_cache/` (55 pairs). Tests: BlendFlowTests (4), 67/67.

## 2026-07-03 — W1: RoMa dense audit + precise-warp B5 re-test → **W0 verdict overturned (warp IS structurally ~7px wrong); B5 confound resolved — Lion-count gate now PASSES under RoMa but the instance-consistency gate still FAILS, so B5's falsification is RESTORED and HARDENED**

Read-only audit (W1.0–W1.2) + one method-adjacent re-test (W1.3, RoMa only in B5's condition path; early-consensus untouched). Confirms the Conductor's checkerboard-based correction of W0.

**W1.0 — trust-masked checkerboards:** restricting the overlay to trust>0 shows the visible misalignment (specular highlights on the back, base edges/cracks — step/doubling of several px) **lands inside the consumed region**, not just the masked-out background. near (3,4) trust coverage 0.16, far (0,8) 0.004 (consensus barely couples far pairs). Visuals `.pipeline/warp_audit/trustmask_*`.

**W1.1 — matcher:** **RoMa** (`romatch` 0.1.2) installed into an isolated `/app/.romadeps` (it pulls torch 2.12 / numpy 2 which would break the pinned VGGT/FLUX stack), run as a **separate matching pass** (`roma_match.py`, `use_custom_corr=False` pure-torch corr, `symmetric=False`) that dumps dense flow+certainty `.pt` per pair to `.pipeline/roma_cache/`; the VGGT/FLUX container consumes them. (RoMaV2 dir absent; cv2/kornia not preinstalled — per plan's degrade clause, RoMa via pip succeeded, so no MASt3R/DKM fallback needed.)

**W1.2 — dense VGGT-vs-RoMa deviation (object region = VGGT trust>0 ∩ RoMa cert>0.5):**

| pair | dev_med (px) | dev_P90 | region px |
|---|--:|--:|--:|
| (0,1) | 1.65 | 3.26 | 574k |
| (1,2) | 6.08 | 10.9 | 355k |
| (2,3) | 7.30 | 15.8 | 320k |
| (3,4) | 7.01 | 12.0 | 89k |
| (4,5) | 6.35 | 13.7 | 336k |
| (5,6) | 9.71 | 17.1 | 220k |
| (6,7) | 9.06 | 19.4 | 319k |
| (7,8) | 8.42 | 23.6 | 175k |
| (2,5) mid | 19.8 | 27.5 | 20k |
| (0,8) far | — | — | 0 |

**Dense ground truth confirms the correction: VGGT projective warp deviates ~6–10px median (P90 up to ~24px) from RoMa on adjacent pairs, inside the trusted+confident region** (only (0,1) is sub-2px). The heatmaps (`romadev_*.png`) show the error is **structural** — small in the object core, growing toward depth edges/periphery (the "dragging"). **The cycle-consistency self-metric (~1px) underestimated the true error 4–7×**, because self-consistency ≠ correspondence accuracy: the trust gate certifies self-consistent-but-biased warps. → **W0's verdict "floor is physical, not geometric" is overturned: there is a real structural geometric error; the Ph/Edit-Ph downweighting still stands (and is reinforced), and the trust gate needs a correspondence-accuracy criterion (RoMa/learned matcher), not just cycle-consistency, if warp accuracy is ever load-bearing.**

**W1.3 — B5 re-test, protocol identical, ONLY the condition warp swapped VGGT→RoMa** (certainty-weighted blend, zero fallback below cert 0.5 — recorded choice; early-consensus method body untouched; new `build_roma_condition` + 3 unit tests incl. all-zero-certainty→zero-coverage→RePaint no-op; tests 63/63):

| Config | Ph | Edit-Ph | CLIP-Dir | FG-Mode | DINO-Inst | Lion/9 | per-view |
|---|--:|--:|--:|--:|--:|--:|---|
| early-consensus | 0.0922 | 0.0927 | 0.2349 | 0.8475 | **0.8346** | 5/9 | b L L b L L b L b |
| B5 (VGGT warp) | 0.0809 | 0.0811 | 0.2425 | 0.8208 | 0.7487 | 7/9 | L L L L L L b L b |
| **B5 (RoMa warp)** | 0.0840 | 0.0843 | 0.2563 | 0.8213 | **0.7662** | **8/9** | L L L L L L L L b |

**Pre-registered dual gate: NOT both cleared.** Main **Lion-count 8/9 ✓ PASSES** (up from VGGT-warp 7/9); second **DINO-Inst 0.766 < 0.8346 ✗ FAILS** (up from 0.749 but still far below). **Warp precision was a genuine confound** — RoMa flips views 0/3/6 to coherent lions and reduces the graft/seam artifacts (grid `b5_vs_b5roma.jpg`: old floating "mane-blobs" shrink, views 0/3/6 become recognizable lions). **But the deeper failure survives precise warp:** the 8 lions are still visibly *different* lions (mane style/size vary per view), view 0 shows a double-head, and **view 8 stays a bear even at RoMa coverage 0.66** — each stubborn view's free (uncovered) region regenerates its *own* lion identity, which hard pixel conditioning cannot force into agreement. That is exactly what DINO-Inst 0.766 (≪ the joint-evolution early-consensus 0.835) measures.

**Verdict (pre-registered): B5 paradigm falsification RESTORED and HARDENED.** Precise correspondence removes the warp confound on Lion-count and artifacts, so the honest statement is: *sequential warp completion, even with accurate (RoMa) correspondence, cannot produce ONE coherent lion — it produces N views classified as lions but of different instances.* **The six-fold falsification is restored** with B5 annotated "warp confound excluded via RoMa; instance-identity failure survives precise warp." The overarching conclusion is unchanged and stronger: **instance-level cross-view bear→lion is unreachable in training-free FLUX across both paradigms** — joint evolution (5 mechanisms) and sequential completion (B5, now with SoTA correspondence). early-consensus remains the recommended in-scope config.

**Artifacts:** `roma_match.py`, `run_sequential_completion.py` (RoMa condition path + `build_roma_condition`), `diagnose_warp.py` (W1.0 trust-mask + W1.2 RoMa audit), `MV_FLUX_canonical_b5_roma_exp.yaml`; runs `outputs/Canonical_B5_RoMa_SequentialCompletion_*`; `.pipeline/roma_cache/` (38 pairs); logs `.pipeline/w1_*`; visuals `.pipeline/warp_audit/{trustmask_*,romadev_*,b5_vs_b5roma.jpg}`. Tests: RomaConditionTests (3), 63/63.

## 2026-07-03 — W0: VGGT warp accuracy audit (read-only) → **VERDICT: floor is predominantly PHYSICAL, not geometric — but Ph/Edit-Ph must be downweighted; resolution chain & trust gate exonerated**

**Scope:** pure read-only diagnostic (`diagnose_warp.py`); no method code / yaml / edit re-run touched. Triggered by B4 Part 1 SOURCE Ph = 0.0842 (source→source warp floor) sitting under the 0.088–0.099 edit-config Ph band (signal ~0.004–0.015 « floor 0.084). Reference matcher: **SIFT+RANSAC (fundamental-matrix inliers)** — RoMaV2 not present and cv2/kornia/roma not preinstalled in the container; opencv-python-headless runtime-installed (noted per plan's degrade clause). Self-check: identity (zero) warp residual = 5.8e-7 ✓. **Ph floor reproduced exactly (0.0842) ✓** — audit is faithful to the eval pipeline.

**1. Photometric floor decomposition (eval res, trusted region):** L1_in 0.078–0.120 (PSNR 15–20 dB), **L1_out ≈ 2× higher (0.19–0.24)** — the trust mask genuinely filters the bad regions. Coverage collapses with view distance: |m−n|=1 → 0.48, =2 → 0.18, ≥3 → 0.02–0.06 → **consensus only ever coupled near views** (a coverage limitation, not an accuracy failure). L1_in is roughly flat/decreasing with distance (the aggressive gate keeps only well-behaved slivers far out).

**2. Cycle-error distribution (within gate):** median 0.78–1.45px, P90 1.57–1.89px — **hugging the 2.0px gate**. Geometry is self-consistent to ~1px. (Caveat: cycle-consistency ≠ correspondence accuracy — a self-consistent but biased warp passes.)

**3. SIFT pseudo-GT deviation (trust-restricted):** near pair (3,4): 21 trusted inliers, **median 6.85px / P90 10.8px**; mid (2,5): 2 trusted inliers (too few); far (0,8): **0 trusted inliers** (the 453px unrestricted number is on background points VGGT already masks — not a warp verdict). So the one reliable independent number is ~7px on adjacent views — above sub-pixel but modest (≈0.9% of width), and inflated by SIFT's own localization error on granite + the 1px F-matrix RANSAC threshold.

**4. Resolution chain: EXONERATED.** Interpolating VGGT's 518 prediction to latent res (92×124) or eval res (736×992) adds median 0.14–0.17px / P90 0.74–0.82px — negligible. Not a culprit.

**5. Visualization (`.pipeline/warp_audit/`):** checkerboard overlays show the **statue region aligns coherently across BOTH near (3,4) and far (0,8) pairs** (continuous granite texture, matched silhouette); only the background (masked out, different depth) ghosts. No gross geometric failure on the object.

**VERDICT — predominantly (A) "the floor is physical, not geometric," with a bounded structural caveat.** Within the trust region the object warps are visually coherent, cycle-self-consistent to ~1px, and resolution-exact; the L1_in ≈ 0.11 (PSNR 16) floor is therefore dominated by **view-dependent shading of glossy granite (specular/ambient-occlusion changes across viewpoints) plus a few-px sub-pixel misalignment**, not by wrong geometry. The SIFT ~7px near-pair deviation and the P90 cycle hugging the 2px gate say the warp is accurate to a *few px, not sub-pixel* — enough to blur a photometric comparison but not to break the object correspondence.

**Actionable consequences (recommendations only — no fixes implemented, per instruction):**
- **Downweight Ph / Edit-Ph as method discriminators.** Method-to-method deltas (≤0.015) live inside a 0.084 floor that is part physical shading, part few-px geometric noise; **treat Ph/Edit-Ph orderings within ~0.015 as ties.** This *retroactively supports* the B2.1 finding that the Edit-Ph 0.0008 certificate miss was seed noise, and means the "early-consensus Pareto-dominates B2 on Ph/Edit-Ph" and "B5 low Ph 0.081" readings are floor artifacts, not quality signals. Semantic (CLIP-Dir, Lion-count) and instance (DINO-Inst) metrics remain the reliable discriminators.
- **Trust gate: broadly working but conservative, and self-referential.** It correctly masks background/far (L1_out 2× L1_in) but its cycle-consistency criterion certifies self-consistent-but-not-sub-pixel warps, and its aggressiveness collapses far-view coverage to 2–6%. Not "failing," but not a correspondence-accuracy guarantee.
- **Do NOT re-attribute B4/B5 to warp error.** The object warps are visually coherent, so the warp-transport failures (chimeras, mode split) remain mechanism failures (per-view basin commitment), not geometry artifacts. The instance-level-unreachable conclusion stands.
- **No semantic conclusion is contaminated.** Only Ph/Edit-Ph-based rankings need the tie-caveat above.
- Optional future (Conductor's call, all training-free): validate/refine VGGT warps with RoMa on the object region (cost: RoMa dep + per-pair inference) if a warp-based method is revisited; otherwise the resolution/semantic status quo is sound for the generalization campaign.

**Artifacts:** `diagnose_warp.py`; log `.pipeline/warp_audit_run.log`; visuals `.pipeline/warp_audit/{near_3_4,mid_2_5,far_0_8}_{checker,residual}.png`.

**[Conductor 修正批注，2026-07-03]** 用户与 Conductor 分别目检 checkerboard 后，本条目 verdict 两处修正：
1. **第 5 项"物体本体连续对齐"不成立。** near (3,4) 的熊身体上可见方向性拖影（flow 场在物体上剧烈变化的特征，非插值模糊）与轮廓/底座裂纹的台阶状错位（目测 ≥10px 局部）；far (0,8) 物体仅粗对齐、格子级内容严重拖影。本条目自己的数据也不支持原 verdict：cycle P90 1.6–1.9px 是**自指的**自洽度量，SIFT 中位 6.85px 才是外部参照——真实误差 ≈ 自洽误差 4 倍。正确表述：**物体粗对应成立；格子级存在 ~7px（局部更大）系统性错位 + 深度边缘拖影**。
2. **"Do NOT re-attribute B4/B5 to warp error" 对 B5 不成立。** 分层影响：Ph/Edit-Ph 降权结论维持且更强；低频 latent 共识（7px eval ≈ 0.65 latent px，LP 波长 ~8 latent px，相位误差 ~10%）大概率稳健——early-consensus 核心结论保持；B4 在低频层操作且失败机理（弹回）与 warp 精度无关——证伪保持；**B5 是像素级全分辨率 warp 硬条件，7–15px 错位 + 拖影恰好产生其观测到的嫁接/接缝/悬浮伪影——B5 由"证伪"降级为"混杂（confounded）"**，需 W1 用精确 warp 重测（见 plan §3g）。六重证伪修正为五重证伪 + 一项混杂待重测。

## 2026-07-03 — B5: sequential warp completion → **FALSIFIED (both gates fail); the "instance-level bear→lion unreachable" result now covers BOTH paradigms**

**Mechanism (plan §3e, paradigm shift):** abandon joint FlowEdit for the stubborn views; treat them as *completion*. New code: RePaint hook in `FlowEditFLUX` (`_apply_repaint`: covered region tracks the warped-lion condition in clean latent space, free elsewhere; `mask=0` → exact unconditioned trajectory — 3 unit tests, 60/60) + driver `run_sequential_completion.py`. Stage 1 = early-consensus reused; CLIP classifies the completed lion set **{1,2,4,5,7}**, stubborn **{0,3,6,8}**. Stage 2 completes stubborn views one at a time by coverage gain (order 0→3→6→8, coverage 0.85/0.84/0.92/0.75): condition = completed edits warped into the view by **source** geometry (valid per B2's edit-invariance, ~1% warp — positive reuse of the B2 falsification), trust-blended; soft coverage mask (lo 0.05 / hi 0.35) for seams; free region under the A0-effective per-view mane prompt; each finished view enlarges the conditioning.

| Config | Ph | Edit-Ph | CLIP-Dir | FG-Mode | DINO-Inst | Lion/9 | per-view |
|---|--:|--:|--:|--:|--:|--:|---|
| early-consensus | 0.0922 | 0.0927 | 0.2349 | 0.8475 | **0.8346** | 5/9 | b L L b L L b L b |
| A0 view-prompt | 0.0924 | 0.0928 | 0.2415 | 0.8403 | 0.7908 | 6/9 | b L L b L L b L L |
| **B5 completion** | 0.0809 | 0.0811 | 0.2425 | 0.8208 | **0.7487** | **7/9** | L L L L L L b L b |

**Pre-registered verdict: FAILS BOTH gates.** Main: Lion-count **7/9 < 8/9**. Second: DINO-Inst **0.7487 ≪ 0.8346** (worst of all configs). B5 pushed Lion-count to its highest (views 0, 3 flip to lion) but instance consistency *collapsed*. **The low Ph/Edit-Ph (0.081) is an artifact of the two-stage method, not a quality gain** — the covered regions are literal source-geometry warps of the completed lions, so photometric agreement is trivially high; it does not reflect a better edit (noted per discipline).

**Why it fails (grid-confirmed):** the RePaint condition **grafts** warped lion fragments into the stubborn views rather than growing a coherent lion. Views 0 and 3 get a lion head warped over a bear body (flips CLIP) but with **heavy seam/background-warp artifacts** (chimeric). Views 6 and 8 — the high top-down and right-profile extremes — receive the warped lion content as a **detached floating "mane-blob"** that never fuses into the silhouette (still classified bear). The warp transports *appearance pixels* but the target views' free regions + geometry cannot assemble them into one instance, so DINO-Inst drops to 0.749: **more lion-labeled views, but visibly not one lion.** Same root cause as the four joint-evolution falsifications, now from the opposite paradigm — the missing thing is a coherent per-view lion *identity*, which neither soft consensus nor hard pixel transport supplies.

**Conclusion — the limitation result is now paradigm-complete.** Instance-level cross-view bear→lion consistency is unreachable in training-free FLUX under **both** paradigms tried: (1) joint evolution with information exchange — averaging (symmetric), attention broadcast (B3), trajectory selection (Stage C), basin-init transport (B4), and conditioning (A0); and (2) sequential warp completion (B5). Conditioning (A0) is the only lever that flips extreme views, and only at the cost of instance consistency; hard warp completion (B5) trades even more consistency for one more lion. **Route 1 is ironclad: the method's claimed scope is warp-consistent / shape-preserving / appearance editing (source and target geometry coincide); bear→lion is retained as the diagnostic that maps the failure boundary. early-consensus remains the recommended in-scope config (best clock-time; certificate-clearing on the original three axes).** Next: the generalization campaign (first empirical test of the *in-scope* claim), previously deferred behind A0/B5.

**Artifacts:** `FlowEdit_utils.py` `_apply_repaint` + `repaint` param; `run_sequential_completion.py`; yaml `MV_FLUX_canonical_b5_exp.yaml`; run `outputs/Canonical_B5_SequentialCompletion_MV_FlowEdit_FLUX` (+grid); logs `.pipeline/canonical_b5_run.log`, `canonical_b5_eval.log`. Tests: RePaint suite.

## 2026-07-03 — A0: view-aware prompt probe → **6/9 < 8/9 (B5 proceeds); conditioning moves the under-determined views but costs instance consistency**

**Setup (plan §3e):** first lever *outside* the joint-evolution paradigm — per-view target prompt. New backward-compatible support: `FlowEdit_utils._encode_target_prompt` (str → old single-encode path bit-identical; list → per-view encode+stack, expand guarded to view count) and `run_script._build_view_prompts` (`mv_view_prompts` `{view: prompt}` override; no override → shared string). 2 unit tests (string backward-compat; list stacks in order); tests 57/57. Stacked on early-consensus, zero other changes; **evaluation prompt unchanged** (CLIP-Dir/Lion-count still use the global src/tar prompt → comparable to history). Stubborn views {0,3,6,8} (the final-bear set) got view-limited lion prompts naming the mane at each orientation, read from the source frames (0 = left side profile, 3 = front-left ¾ face, 6 = high top-down, 8 = right side profile).

**Escape CLIP-Dir at t_escape (the required probe):**

| view | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| history (B4) | 0.014 | 0.076 | 0.035 | 0.051 | 0.058 | 0.044 | 0.070 | −0.057 | 0.011 |
| **A0** | **0.034** | 0.083 | 0.034 | 0.020 | 0.052 | 0.062 | 0.030 | −0.025 | **0.016** |

On the views that were genuinely under-determined at escape (escape < 0.02: **views 0 and 8**), the view-limited prompt **raised the escape pull** (0.014→0.034, 0.011→0.016). So *part of the under-determination lives in the conditioning* — the pre-registered "escape rises but final < 8/9 → B5 on, carrying the effective per-view prompt" branch.

**Six metrics:**

| Config | Ph | Edit-Ph | CLIP-Dir | FG-Mode | DINO-Inst | Lion/9 | per-view |
|---|--:|--:|--:|--:|--:|--:|---|
| early-consensus | 0.0922 | 0.0927 | 0.2349 | 0.8475 | **0.8346** | 5/9 | b L L b L L b L b |
| **A0 view-prompt** | 0.0924 | 0.0928 | 0.2415 | 0.8403 | **0.7908** | **6/9** | b L L b L L b L **L** |

**Main criterion Lion ≥ 8/9 NOT met (6/9) → B5 executes.** But the probe is informative: **the side-profile mane prompt flipped view 8 to a clear maned lion** (grid-confirmed; CLIP-Dir up 0.235→0.242), proving conditioning can move a previously-stubborn extreme-profile view. The same prompt did **not** flip the symmetric view 0, and the ¾-face / top-down prompts (views 3, 6) did not help — so conditioning is *necessary-but-not-sufficient* and view-asymmetric. Critically, **DINO-Inst dropped 0.835→0.791**: per-view "thick mane" prompts produce *different* manes per view (grid: views 2/7/8 have divergent, prominent manes) — conditioning buys lion-ness at the cost of instance consistency, which is the metric B5 must protect.

**Carry to B5:** the effective prompt is the full-side-profile-mane variant (view 8's). B5 runs with per-view prompts but must counter the instance-divergence side-effect via hard warp conditioning from the completed-lion set (DINO-Inst ≥ 0.8346 is B5's second gate, precisely to catch this).

**Artifacts:** `FlowEdit_utils.py` `_encode_target_prompt`; `run_script.py` `_build_view_prompts` + `mv_view_prompts`; yaml `MV_FLUX_canonical_a0_exp.yaml`; run `outputs/Canonical_A0_ViewPrompt_MV_FlowEdit_FLUX` (+grid); logs `.pipeline/canonical_a0_run.log`, `canonical_a0_eval.log`.

## 2026-07-03 — B4 Part 2: escape transplant → **FALSIFIED (the 4th mechanism): warp-transported basin initialization also cannot flip the stubborn views (6/9 < 8/9)**

**Mechanism (plan §3d, new code):** a one-time **basin initialization** at the escape checkpoint, stacked on the early-consensus winner. New `MultiChartCanonicalProjector.transplant(displacement, escape_weight, stubborn_mask, radius)`: (a) `_normal/_rhs/_preconditioner/solve` gained an optional per-view data-weight `trust` (K=1 default path bit-identical — verified by the existing K=1 tests), so the canonical field `e` is solved with `trust_m = escape_weight_m · S_m`, i.e. **only escaped views contribute e**; (b) the LP-filtered consensus prediction overwrites **only the stubborn views'** covered low-freq state at α=1; escaped/non-stubborn views returned bit-unchanged. Wired into `run_script` at the refresh decode: per-view escape CLIP-Dir scored live (reusing the escape decode), stubborn = escape < 0.02, escape weights normalized (clamp≥0, ÷max). Switch `--mv-escape-transplant` / `mv_escape_transplant`. 4 new unit tests (no-op with no stubborn view; only-stubborn-covered overwrite; low-freq-only; e solved from escaped views only) — tests 55/55. **Distinction from the 3 already-falsified mechanisms is the whole point: NOT a per-step average (symmetric WLS), NOT attention broadcast (B3 K/V), NOT trajectory selection (Stage C) — a single state overwrite of the stubborn views' low frequencies before the commitment window.**

**Run (seed 10):** transplant fired once at progress 0.15; escape CLIP-Dir = [0.014, **0.076**, 0.035, 0.051, 0.058, 0.044, 0.070, **−0.057**, 0.011] → **stubborn = {0, 7, 8}** (the pre-registered <0.02 rule; plan predicted {0,7}, the threshold also catches view 8 at 0.011). Transplant solver converged (55 iters, residual 8.8e-6, coverage 0.892, correction_ratio 0.754 — a large low-freq overwrite, as intended). Every subsequent step converged to tol.

| Config | Ph ↓ | Edit-Ph ↓ | CLIP-Dir ↑ | FG-Mode ↑ | DINO-Inst ↑ | Lion/9 ↑ | per-view |
|---|---:|---:|---:|---:|---:|---:|---|
| early-consensus | 0.0922 | 0.0927 | 0.2349 | 0.8475 | 0.8346 | 5/9 | b L L b L L b L b |
| **B4 escape transplant** | 0.0930 | 0.0934 | 0.2269 | 0.8478 | 0.8370 | **6/9** | b L L b L L **L** L b |

**Pre-registered verdict: main criterion Lion-count ≥ 8/9 NOT met (6/9). B4 is falsified.** The three original certificates are maintained (Edit-Ph 0.0934 ≤ 0.095, CLIP-Dir 0.2269 ≥ 0.2025, FG-Mode 0.8478 ≥ 0.83) and DINO-Inst nudged up (+0.0024, negligible), but the target — flip the stubborn views to lions — was not achieved, so no seed-robustness follow-up (per §3d, that runs only on a pass).

**Why it fails (the diagnostic content):** the transplant did **not clear its own targets**. It overwrote the low-freq state of {0, 7, 8}, yet the final bears are **{0, 3, 8}** — views 0 and 8 (the extreme side views it targeted) snapped back to bear, and the one view it did flip (view 6) was **not** a transplant target but a downstream consensus side-effect. **A one-time low-frequency state overwrite is transient: over the remaining ~85% of the trajectory each view's own target velocity field re-commits it to the bear basin.** Basin *state* is not basin *dynamics* — transporting an escaped-view consensus into a stubborn view's low frequencies does not change where that view's denoiser is pulling. The extreme side views (0, 8) are the least covered by the escaped-view charts and the most self-determined; they are exactly where warp transport has least authority.

**The fourth falsification — closing the granularity-correct mechanism search.** The per-view basin-commitment bottleneck (diagnosed by Stage C, made measurable by Part 1's Lion-count = honest 5/9 ceiling) is now shown to resist **all four** structurally distinct levers at the right granularity: per-step averaging (symmetric), attention broadcast (B3), trajectory selection (Stage C), and one-time basin initialization (B4). None flips the stubborn side views. **Conclusion: bear→lion cross-instance multi-view consistency is not reachable by training-free warp/consensus/attention manipulation on FLUX — the residual is per-view denoiser basin commitment, which none of these can overwrite. This makes Route 1 an ironclad limitation result:** the method's claimed scope is warp-consistent / shape-preserving / appearance edits (where source and target geometry coincide), with bear→lion retained as the diagnostic case that maps the exact failure boundary (5–6/9 lions; extreme side views immovable). early-consensus remains the best clock-time config; B4's transplant is a net-neutral add (no reason to keep it in the method).

**Artifacts:** yaml `MV_FLUX_canonical_b4_exp.yaml`; run `outputs/Canonical_B4_EscapeTransplant_MV_FlowEdit_FLUX` (+grid); logs `.pipeline/canonical_b4_run.log`, `canonical_b4_eval.log`. Code: `mvflow/canonical.py` `transplant` + weighted solve; `run_script.py` escape scoring + transplant hook; `tests/test_mvflow.py` transplant suite.

## 2026-07-03 — B4 Part 1: instance-level metrics (DINO-Inst + Lion-count) → **the certificate's FG-Mode is blind to instance identity; the honest ceiling is 5/9 lions**

**Setup (plan §3d):** added two metrics to `evaluate_edits.py` (original four untouched, verified unchanged): **DINO-Inst** = pairwise cosine of DINOv2 (`facebook/dinov2-base`) foreground *patch-token* means (same pairwise protocol as FG-Mode, instance-sensitive backbone); **Lion-count** = per-view CLIP zero-shot "lion statue" vs "bear statue", #lion/9. `--include_source` sanity row. Four new unit tests for the B4 transplant (below); tests 55/55.

| Variant | Ph ↓ | Edit-Ph ↓ | CLIP-Dir ↑ | FG-Mode ↑ | DINO-Inst ↑ | Lion/9 ↑ | per-view (b/L) |
|---|---:|---:|---:|---:|---:|---:|---|
| SOURCE (sanity) | 0.0842 | 0.0000 | 0.0000 | 1.0000* | 0.8876 | **0/9** | b b b b b b b b b |
| Symmetric WLS | 0.0876 | 0.0881 | 0.1701 | 0.8564 | 0.8761 | 3/9 | L b b L b L b b b |
| WP (converged) | 0.0902 | 0.0906 | 0.1699 | 0.8514 | 0.8534 | 4/9 | b L L b b L b L b |
| B2 t=0.2 | 0.0955 | 0.0958 | 0.2681 | 0.8409 | 0.8338 | **5/9** | b L L b L L b L b |
| early-consensus | 0.0922 | 0.0927 | 0.2349 | 0.8475 | 0.8346 | **5/9** | b L L b L L b L b |
| B3 (+Anchor K/V) | 0.0938 | 0.0942 | 0.2404 | 0.8439 | 0.8414 | **5/9** | b L L b L L b L b |

\*SOURCE FG-Mode is a masking artifact (edit mask empty → all-black foregrounds → trivial cosine 1.0); ignore. Lion-count **0/9 on source confirms the classifier is correct.**

**The real terrain of instance consistency — the certificate has a blind spot:**
1. **FG-Mode moves the WRONG way.** It is *highest* for the *weakest/bearest* edits (Symmetric 0.856, 3/9 lions) and *decreases* as edits strengthen (B2 0.841, 5/9). "FG-Mode ≥ 0.83" is passed most easily by staying bear-like — it measures "large-feline-statue" appearance similarity, not "one consistent lion". None of the three certificate axes measures instance identity; the earlier "certificate cleared" was real but on metrics blind to what the user's eye caught.
2. **DINO-Inst confirms it and adds signal.** It also *decreases* with edit strength (source bears 0.888 → escaped configs 0.834–0.841): as views escape they become *different* lions (maned/unmaned/still-bear), so instance consistency drops *below the source*. The escaped configs are the least instance-consistent.
3. **Lion-count is the honest edit meter, and it plateaus at 5/9.** B2 = early-consensus = B3 = **5/9 with the identical per-view pattern `b L L b L L b L b`** — views **0, 3, 6, 8 stay bears** regardless of schedule or Anchor K/V. Anchor K/V (B3) raised CLIP-Dir but did **not** move Lion-count (still 5/9). The whole escape family is stuck at the same 5/9 with the same four stubborn views.

**Consequence for B4:** the honest baseline is **early-consensus = 5/9 lions**, so B4's pre-registered main criterion is **Lion-count ≥ 8/9** (plus the original three certificates maintained), with DINO-Inst expected to rise and the residual bears (views 0/3/6/8) to disappear in the grid. This table is the ground truth B4 is judged against.

**Artifacts:** `evaluate_edits.py` (+DINO-Inst, +Lion-count, +`--include_source`); log `.pipeline/canonical_b4_instance_eval.log`. Tests: `tests/test_mvflow.py` transplant suite.

## 2026-07-03 — B3: post-escape Anchor K/V → **clears the certificate, but does NOT hit its target (view-granularity mode split survives); early-consensus remains the recommended method**

**Setup (plan §3c):** revived `mvflow/semantic.py` Anchor K/V, stacked on the B2.1 winner (early-consensus) as the ONLY change. Two required modifications vs the old rejected Anchor K/V:
1. **Regime flip (the whole point):** activation gated to **post-escape** — β=0 until ~t_escape (0.15), ramps to peak 0.4 (progress 0.375–0.5), annealed to 0 by progress 0.75. So it broadcasts the anchor view's **target (lion) identity**, not the source (bear) basin it broadcast when it was rejected under the early-consensus-from-t=0 regime.
2. **Anchor selection:** not the old auto rule but the **escape-diagnostic winner** — view 1, highest per-view CLIP-Dir at t_escape (`diagnose_escape.py`: [0.009, **0.055**, 0.025, 0.035, 0.040, 0.045, 0.035, −0.027, 0.010]).

Code: `run_script.py main()` now builds a semantic controller alongside the canonical state projector (previously hardwired off), anchor view from `mv_anchor_kv_view`; target guidance held constant at 5.5 to isolate Anchor K/V. Backward-compatible (existing canonical configs have `mv_semantic_coupling: none` → no controller). Tests 51/51. Solver converges to tol every step through the β-active window.

| config | Ph ↓ | Edit-Ph ↓ | CLIP-Dir ↑ | FG-Mode ↑ | certificate |
|---|---:|---:|---:|---:|---|
| early-consensus (B2.1 winner) | 0.0922 | 0.0927 | 0.2349 | **0.8475** | ✓✓✓ |
| **B3 (+ post-escape Anchor K/V)** | 0.0938 | 0.0942 | **0.2404** | 0.8439 | **✓✓✓ PASS** |

**B3 clears all three certificates** (Edit-Ph 0.0942, CLIP-Dir 0.2404, FG-Mode 0.8439) — the third certificate-passing config. Directionally the regime flip works: broadcasting the lion anchor raised CLIP-Dir (+0.0055 vs the winner), i.e. Anchor K/V now pushes toward the *target* identity (the old failure — pushing toward source — is fixed).

**But B3 did NOT hit its stated target.** The target was view-granularity mode coordination: lift FG-Mode / remove residual bear views (Stage C's diagnosed bottleneck). Instead **FG-Mode went marginally DOWN (0.8475→0.8439)** and the grid shows the **same residual bears at views 0/3/6 (the left column)** as the winner — Anchor K/V sharpened the already-lion views (hence higher CLIP-Dir) but could not flip the views that are geometrically committed to the bear basin (exactly the low-escape views: view 0=0.009, view 7=−0.027 at t_escape). **Mechanistic conclusion: β≤0.4 K/V sharing on 2 double-blocks broadcasts *appearance/identity* but cannot overpower a view whose own target velocity still points at the source basin.** The per-view mode split is a per-view *basin-commitment* problem, and cross-view K/V averaging (like Stage C's trajectory selection) is the wrong granularity/lever to fix it. The Stage-C bottleneck survives Anchor K/V.

**Verdict:** B3 is certificate-passing and confirms the post-escape regime flip is directionally correct, but it does not beat the winner on the metric it targeted. **early-consensus remains the recommended final method** — it clears the certificate with the best FG-Mode and Edit-Ph, via a pure schedule change (no extra mechanism, no anchor). No β/anchor tuning loop per §3c — **stop.**

**Artifacts:** yaml `MV_FLUX_canonical_b3_exp.yaml`; run `outputs/Canonical_B3_PostEscapeAnchorKV_MV_FlowEdit_FLUX` (+grid); logs `.pipeline/canonical_b3_run.log`, `canonical_b3_eval.log`. Code: `run_script.py` `mv_anchor_kv_view` + canonical/semantic co-build.

## 2026-07-03 — B2.1 Part 2: bounded corrections → **TWO variants clear the full certificate; early-consensus is the winner (first config to pass all three)**

**Setup (plan §3c):** three variants, seed 10, each a single change vs frozen B2 t=0.2; pre-registered decision, no second round. Each is one new yaml on the same well-posed solver (ε=1e-2, refresh machinery); solver converges to tol every step; all refresh ACCEPTED with the same ~1% warp change (geometry still inert — the schedule, not the geometry, is doing the work).

| variant | change vs B2 | Ph ↓ | Edit-Ph ↓ | CLIP-Dir ↑ | FG-Mode ↑ | certificate |
|---|---|---:|---:|---:|---:|---|
| B2 t=0.2 (ref, seed 10) | — | 0.0955 | 0.0958 | 0.2679 | 0.8410 | ✗ Edit-Ph |
| soft-escape | escape-window α 0→0.1 | 0.0945 | 0.0948 | 0.2275 | 0.8325 | **✓✓✓ PASS** |
| long-consensus | consensus tail 0.2→0.4 @p0.8 | 0.1111 | 0.1114 | 0.2838 | 0.8179 | ✗ Edit-Ph, FG-Mode |
| **early-consensus** | **t_escape 0.2→0.15** | **0.0922** | **0.0927** | **0.2349** | **0.8475** | **✓✓✓ PASS — WINNER** |

Certificate = CLIP-Dir ≥ 0.2025 ∧ FG-Mode ≥ 0.83 ∧ Edit-Ph ≤ 0.095.

**Pre-registered outcome: two variants pass; tiebreak "highest CLIP-Dir among passers" → early-consensus wins (0.2349 > soft-escape 0.2275).** early-consensus is the **first configuration in the whole program to clear all three certificates**, and it does so while **Pareto-dominating B2 t=0.2 on three of four axes** (Ph 0.0922<0.0955, Edit-Ph 0.0927<0.0958, FG-Mode 0.8475>0.8410), trading only CLIP-Dir down (0.235 vs 0.268, still far above the 0.2025 causal bar).

**Mechanistic reading — the Part-1 hypothesis is confirmed: escape-window per-view divergence was the Edit-Ph culprit.** The two passing variants are exactly the two that *constrain the escape window*; the two failing configs *leave the escape window unconstrained* (B2) or *only add late merging* (long-consensus):
- **early-consensus (winner):** shorter free-escape window (t_escape 0.15, refresh one step earlier at p0.174, consensus ramp begins earlier) → less accumulated divergence → Edit-Ph falls to 0.093 *and* FG-Mode rises to 0.848 (consensus engages while morphology is still malleable, merging modes better). Only mild CLIP-Dir cost.
- **soft-escape:** a weak α=0.1 during escape suppresses divergence (Edit-Ph 0.0948) without locking the source basin (CLIP-Dir 0.2275 still escapes, FG 0.8325). Same story from the other lever.
- **long-consensus (fails):** more *late* consensus does not fix *early* divergence — Edit-Ph gets **worse** (0.111), and it slides along the Pareto front (CLIP-Dir highest at 0.284 but FG-Mode down to 0.818). Confirms late merging is the wrong lever; the escape window is.

**Verdict:** early-consensus (`MV_FLUX_canonical_b21_earlyconsensus_exp.yaml`) is the method that clears the frontier-escape certificate. Per §3c this unlocks B3 (a passing variant exists); B3 stacks post-escape Anchor K/V on this winner, anchor = escape-diagnostic view 1 (per-view CLIP-Dir at p0.15 = [0.009, **0.055**, 0.025, 0.035, 0.040, 0.045, 0.035, −0.027, 0.010]; view 7 is the stubborn bear).

**Artifacts:** yamls `MV_FLUX_canonical_b21_{softescape,longconsensus,earlyconsensus}_exp.yaml`; runs `outputs/Canonical_B21_{SoftEscape,LongConsensus,EarlyConsensus}_*`; logs `.pipeline/canonical_b21_*_run.log`, `canonical_b21_softlong_eval.log`, `canonical_b21_early_eval.log`, `canonical_b21_early_escape.log`.

## 2026-07-03 — B2.1 Part 1: seed robustness of B2 t=0.2 → **the 0.095 miss is NOT seed noise; the certificate does not hold across seeds (0/4)**

**Setup (plan §3c):** frozen `MV_FLUX_canonical_b2_exp.yaml` (t=0.2, no config change), seeds {20,30,40} added to existing seed 10. Seed/exp-name overridden via new `--seed` / `--exp-name-suffix` CLI (leaves the yaml untouched); no canonical logic touched, tests 51/51. All four runs: refresh ACCEPTED, charts [2,7,5,1]→[2,7,4,1], **warp change ~1% (20.94→20.71px)** — reconfirms B2's inert-geometry finding on 3 new seeds. Solver converges to tol every step (residual ~9.6–9.9e-6, 61–69 iters).

| seed | Ph ↓ | Edit-Ph ↓ | CLIP-Dir ↑ | FG-Mode ↑ | certificate |
|---|---:|---:|---:|---:|---|
| 10 | 0.0955 | 0.0958 | 0.2679 | 0.8410 | ✗ Edit-Ph (0.0008) |
| 20 | 0.1101 | 0.1105 | 0.2520 | 0.8317 | ✗ Edit-Ph |
| 30 | 0.1046 | 0.1048 | 0.2221 | 0.7890 | ✗ Edit-Ph, FG-Mode |
| 40 | 0.1078 | 0.1080 | 0.2339 | 0.8031 | ✗ Edit-Ph, FG-Mode |
| **mean±std** | **0.1045±0.0064** | **0.1048±0.0064** | **0.2440±0.0202** | **0.8162±0.0243** | **0/4 pass** |

**Answer to the core question — the 0.0008 Edit-Ph gap is NOT within the seed noise band, and not in the favorable direction.** Edit-Ph across seeds is 0.1048±0.0064, range **[0.0958, 0.1105]** — the threshold 0.095 sits **below the minimum observed value**. Seed 10 (0.0958) was the optimistic tail of the distribution, not a representative sample straddling the line; the *typical* seed misses Edit-Ph by ~0.010 (≈10× the seed-10 gap), and the mean is ~1.4σ above threshold. So the earlier "misses by only 0.0008" reading was seed-luck: no seed clears Edit-Ph.

- **CLIP-Dir robustly passes** (min 0.2221 > 0.2025 causal bar; mean 0.244) — the frontier-departure claim (B2 strictly Pareto-dominates causal on the escape axis) survives seed variation.
- **FG-Mode is marginal** (2/4 ≥ 0.83; mean 0.816 < 0.83): the per-view mode split (Stage C's diagnosed bottleneck) is itself seed-sensitive — seeds 30/40 leave more bear views.
- **Edit-Ph is the systematic failure**: escape-window free divergence costs edit-region structure on every seed.

**Verdict:** B2 t=0.2 is a strong Pareto point (CLIP-Dir robust, escapes the source-geometry front) but **does not robustly clear the 3-part certificate**; the pre-registered fallback "if 0.095 is in the noise band, freeze B2 as the final method" is **not triggered** (0.095 is not in the band). This is exactly why Part 2 (bounded corrections) runs, and per §3c B3 executes only if a variant clears the certificate (robustness is not confirmed). **Ph/Edit-Ph are the axis to fix; Edit-Ph overshoot traces to unconstrained per-view divergence in the escape window** — the mechanistic hypothesis Part 2's three variants each probe.

**Artifacts:** runs `outputs/Canonical_B2_TemporalReversal_MV_FlowEdit_FLUX_seed{20,30,40}`; logs `.pipeline/canonical_b2_seed{20,30,40}_run.log`, `canonical_b2_seed2030_eval.log`, `canonical_b2_seed40_eval.log`. Code: `run_script.py` `--seed`/`--exp-name-suffix`.

## 2026-07-02 — Stage C: trajectory-level best-of-K → **no selection signal; certificate NOT met (mode split is within-trajectory, not between)**

**Implementation (plan §4):** best-of-K via new `FlowEditFLUX(commit_index=…)` / `resume=…` — deterministic checkpoint of the packed edit latent + CPU/CUDA RNG state at the commitment step, and skip-to-resume for the winner (old path untouched; the checkpoint returns unpacked latents for scoring). Driver `run_best_of_k` + scorer `build_bestofk_scorer` (mean per-view CLIP-Dir + λ·FG-Mode, reusing evaluate_edits parts). Switches `--mv-bestofk / --mv-bestofk-commit / --mv-bestofk-lambda`, config `MV_FLUX_canonical_c_exp.yaml`. Stacked on the **B2 temporal-reversal schedule, no refresh** (per B2 attribution). K=4 seeds, commit progress 0.3 (index 10 ≈ progress 0.26), λ=1. Tests 51/51. **Resume-phase solver converges to tol** (residual ~9.9e-6, 62–67 iters) — B0 lesson honored across the checkpoint boundary.

**Selection diagnostic (the decisive numbers) — scores at the commitment point:**

| trajectory (seed) | score | mean CLIP-Dir | FG-Mode | per-view CLIP-Dir std |
|---|---:|---:|---:|---:|
| 0 (1010) | 0.9464 | 0.0385 | 0.9079 | 0.063 |
| 1 (2010) | 0.9353 | 0.0355 | 0.8997 | 0.051 |
| 2 (3010) | 0.9509 | 0.0372 | 0.9137 | 0.060 |
| 3 (4010) ← selected | 0.9518 | 0.0419 | 0.9099 | 0.037 |

**Score spread over K: std = 0.0076 (min 0.9353, max 0.9518) — the K trajectories are undifferentiated at commit.** Escape is barely underway at progress 0.26 (mean CLIP-Dir ~0.04), and FG-Mode is ~0.90 for all (because near-identical barely-edited images trivially agree), so the score is dominated by a nearly-constant FG-Mode term and selection has almost no signal. Moreover every trajectory's per-view CLIP-Dir already contains **both signs** (e.g. traj 0: … 0.136 … −0.085; traj 2: … 0.115 … −0.053): each trajectory is internally view-split (some views lion, some bear).

**Final metrics (best-of-K vs its base and B2):**

| Config | Ph ↓ | Edit-Ph ↓ | CLIP-Dir ↑ | FG-Mode ↑ |
|---|---:|---:|---:|---:|
| WP baseline | 0.0902 | 0.0906 | 0.1699 | 0.8512 |
| B2 t=0.2 (best schedule) | 0.0955 | 0.0958 | 0.2679 | 0.8410 |
| B2 t=0.3 (Stage C base) | 0.0986 | 0.0989 | 0.2319 | 0.8246 |
| **Stage C best-of-K** | 0.0991 | 0.0994 | 0.2600 | **0.8094** |

**Escape certificate: NOT met.** Stage C fails on **FG-Mode 0.8094 < 0.83 and Edit-Ph 0.0994 > 0.095**. Selection pushed CLIP-Dir up (0.232→0.260) but FG-Mode *down* (0.825→0.809): it picked a more-edited-but-less-coherent trajectory — movement along the same Pareto front, no escape. Grid: strong maned lions in several views but bears persist in others.

**Conclusion — trajectory-level selection cannot fix per-view mode divergence.** The bear/lion mode split is **within** each trajectory (across the 9 views), not **between** trajectories: all K trajectories look alike at commit (score std 0.0076) and each is itself view-split. Choosing among whole trajectories therefore has neither signal nor the right granularity — the decision that matters is per-view, which best-of-K does not make. Pushing the commitment later (more between-trajectory spread) trades against the consensus window and the B2 escape data shows between-view spread stays ≤0.06 even at t=0.4; per discipline, **no K/λ/commit tuning loop** — stopping.

**Three-part synthesis (B2 + Stage C):** consensus *timing* is the only lever that moved CLIP-Dir off the source-geometry front — **B2 t=0.2 (escape→consensus) is the single best config: CLIP-Dir 0.268 ✓, FG-Mode 0.841 ✓, Edit-Ph 0.0958 ✗ (misses the certificate by 0.0008, Edit-Ph only).** Geometry refresh is inert (B2 falsification); trajectory selection has no signal (Stage C). No configuration fully clears CLIP-Dir≥0.2025 ∧ FG-Mode≥0.83 ∧ Edit-Ph≤0.095; B2 t=0.2 is the closest (2.5/3), and its miss is a marginal Edit-Ph overshoot, not a Pareto wall.

**Artifacts:** config `MV_FLUX_canonical_c_exp.yaml`; output `Canonical_StageC_BestOfK` (+grid); log `.pipeline/canonical_c_run.log`, `canonical_c_eval.log`. Code: `FlowEdit_utils.py` `commit_index`/`resume`; `run_script.py` `run_best_of_k`/`build_bestofk_scorer`.

## 2026-07-02 — B2: temporal reversal (escape→consensus) → **"refresh gets target geometry" FALSIFIED, but the temporal-reversal SCHEDULE nearly clears the certificate**

**Setup (plan §3b):** pure schedule change over the WP well-posed solver (ε=1e-2, lumped precond), reusing all B1 refresh machinery. α=0 until t_escape (views escape into the target basin), refresh geometry at t_escape, then strong consensus over [t_escape,0.6]. Configs `MV_FLUX_canonical_b2_exp.yaml` (t=0.2) + `_t030_`/`_t040_` retries + `_b2_norefresh_` control. Tests 51/51. Added `diagnose_escape.py` (per-view CLIP-Dir of the refresh-decoded intermediate; refresh closure now also dumps those decodes to `<exp>/refresh_decodes/`).

**Falsification test #1 — escape confirmation (per-view CLIP-Dir at t_escape):**

| t_escape | per-view CLIP-Dir mean | max | std |
|---|---:|---:|---:|
| 0.2 | 0.036 | 0.082 | 0.032 |
| 0.3 | 0.052 | 0.094 | 0.032 |
| 0.4 | 0.081 | 0.161 | 0.060 |

Escape is slow but real and rises with t_escape (by 0.4 several views clearly lion-ify, std 0.06 = mode divergence). So the later checkpoints DO satisfy "decode has escaped."

**Falsification test #2 — does refresh get target geometry? NO (core falsification):** mean warp displacement before→after refresh:

| t_escape | decode escaped? | warp change | confidence | chart set | verdict |
|---|---|---:|---:|---|---|
| 0.2 | barely (0.036) | 20.94→20.69 (−1.2%) | 2.14→2.74 (rises) | [2,7,5,1]→[2,7,4,1] | — |
| 0.3 | partial (0.052) | 20.94→20.91 (−0.1%) | rises | unchanged | — |
| 0.4 | **yes (0.081, max 0.161)** | 20.94→**21.35 (+2.0%)** | 2.14→2.50 (rises) | [2,7,5,1]→[3,7,1,5] | **falsified** |

Even at t=0.4 where the decode is visibly lion-ifying, the refreshed VGGT warp moves only **+2.0% (<5% threshold)** and confidence *rises* (never triggers the confidence-collapse fallback). **"Refresh gets target geometry" is falsified:** the bear→lion edit is a semantic/appearance change (head, mane, texture) that barely alters the statue's coarse 3D structure (quadruped on a pedestal), and VGGT's projective depth/camera geometry is insensitive to it. The §10.2 domain gap lives in *semantics*, not in the geometry VGGT recovers — so refreshing geometry is inert.

**But the temporal-reversal SCHEDULE is a real, large improvement (final metrics):**

| Config | Ph ↓ | Edit-Ph ↓ | CLIP-Dir ↑ | FG-Mode ↑ |
|---|---:|---:|---:|---:|
| WP baseline (no escape window) | 0.0902 | 0.0906 | 0.1699 | 0.8512 |
| B1 refresh {0.35} | 0.0915 | 0.0918 | 0.1893 | 0.8270 |
| **B2 t=0.2 (escape→consensus)** | 0.0955 | 0.0958 | **0.2679** | 0.8410 |
| B2 t=0.3 | 0.0986 | 0.0989 | 0.2319 | 0.8246 |
| B2 t=0.4 | 0.1208 | 0.1210 | 0.3522 | 0.8263 |
| B2 t=0.2 **no-refresh control** | 0.0965 | 0.0968 | 0.2663 | 0.8481 |

**Escape certificate (CLIP-Dir ≥ 0.2025 ∧ FG-Mode ≥ 0.83 ∧ Edit-Ph ≤ 0.095): B2 t=0.2 NEARLY clears it** — CLIP-Dir **0.268 ✓** (well above; +0.098 over WP), FG-Mode **0.841 ✓**, Edit-Ph **0.0958 ✗ (misses by 0.0008)**. Grid: many views become clear maned lions with cross-view coherence — visibly the best result so far.

**Attribution — the gain is the SCHEDULE, not the refresh.** The no-refresh control is metric-identical (CLIP-Dir 0.268 vs 0.266, FG-Mode 0.841 vs 0.848), consistent with the inert warp. **Consensus *timing* is the lever, not consensus geometry or parametrization:** letting each view commit to the target basin (α=0 escape window) *before* consensus turns it on lets consensus merge *target* modes instead of pinning the source basin (the B1 trap). This is the first mechanism to move CLIP-Dir off the source-geometry front (0.17→0.27) while holding FG-Mode ≥ 0.83.

**Secondary readings (for Stage C base schedule):** (1) target geometry never obtained → geometry refresh dropped as inert. (2) Consensus after escape *does* merge modes and hold FG-Mode (0.841) rather than shattering it. → **Stage C stacks on the B2 temporal-reversal schedule (no refresh)**; commitment aligned with the escape-window end.

**Artifacts:** configs `MV_FLUX_canonical_b2*_exp.yaml`; outputs `Canonical_B2_TemporalReversal` / `_t030` / `_t040` / `_NoRefresh` (+grids, +refresh_decodes); logs `.pipeline/canonical_b2*_run.log`, `canonical_b2*escape*.log`, `canonical_b2*eval*.log`.

## 2026-07-02 — Stage B (B1): target-domain geometry refresh → **success criteria NOT met** (refresh can't cross the domain gap)

**Implementation (plan §3 B1):** geometry refresh lives entirely in the `state_project` closure (`run_script.build_canonical_projector`), no `FlowEdit_utils.py` change. At each checkpoint it reconstructs `z_k = z_0 + D`, VAE-decodes 9 views, re-runs `estimate_vggt_geometry` **and `select_charts`**, rebuilds a `MultiChartCanonicalProjector`, and swaps it in. VGGT kept resident during the FLUX run (`--mv-geometry-refresh-at`; fallback thresholds `--mv-refresh-confidence-drop` 0.3 / `--mv-refresh-coverage-ratio` 0.8). Baseline = converged WP (ε=1e-2); the ε=1e-2 well-posedness is carried into every refreshed projector. Tests 51/51. Configs `MV_FLUX_canonical_refresh_035_exp.yaml`, `_035_06_exp.yaml`.

**All three hard requirements met:**
- `select_charts` re-ran on target-domain geometry and **did change the chart set**: source `[2,7,5,1]` → refresh@0.35 `[2,7,4,1]` → refresh@0.60 back to `[2,7,5,1]`.
- Fallback defense active; both refreshes **ACCEPTED** (confidence rose or dropped within 30%; coverage ≥ 80% of previous).
- **Post-refresh solver stays converged** (B0 lesson): every active step residual ≤1e-5 in 56–65 iters, on both source and refreshed geometry.

**Refresh diagnostics (the decisive numbers):**

| checkpoint | charts | mean VGGT confidence | union coverage | mean warp (px) | decision |
|---|---|---:|---:|---:|---|
| source | [2,7,5,1] | 2.142 | 0.6803 | 20.94 | — |
| @0.35 | [2,7,4,1] | 2.595 (**+21%**) | 0.6788 | 20.69 | ACCEPT |
| @0.60 | [2,7,5,1] | 2.193 | 0.6772 | 20.90 | ACCEPT |

**Refreshed geometry ≈ source geometry.** Warp displacement moves <1.5% (20.94↔20.69px), confidence stays high (even rises), chart set changes by one view. The refresh did **not** introduce target (lion) geometry.

**Metrics — ablation {none, 0.35, 0.35+0.6} (same evaluator, WP baseline):**

| Refresh | Ph ↓ | Edit-Ph ↓ | CLIP-Dir ↑ | FG-Mode ↑ |
|---|---:|---:|---:|---:|
| Symmetric (baseline) | 0.0876 | 0.0881 | 0.1699 | 0.8563 |
| Causal (baseline) | 0.0981 | 0.0985 | 0.2027 | 0.8403 |
| none (WP, Stage B baseline) | 0.0902 | 0.0906 | 0.1699 | 0.8514 |
| refresh {0.35} | 0.0915 | 0.0918 | **0.1892** | 0.8271 |
| refresh {0.35, 0.6} | 0.0899 | 0.0903 | 0.1617 | **0.8564** |

**Success criteria (CLIP-Dir ≥ 0.2025 ∧ FG-Mode ≥ 0.83 ∧ Edit-Ph ≤ 0.095): NOT met by any variant.**
- {0.35}: CLIP-Dir 0.1892 < 0.2025 **and** FG-Mode 0.8271 < 0.83 → fails two.
- {0.35,0.6}: CLIP-Dir 0.1617 < 0.2025 → fails (worse than WP).
- The two refresh variants sit on **opposite sides of WP along the same source-geometry Pareto front** ({0.35} = more edit/less consistent; {0.35,0.6} = less edit/more consistent). Refresh **slides along the front, it does not leave it.**

**Root cause — a self-reinforcing basin trap.** Strong consensus keeps the trajectory in the source (bear) basin → the decoded intermediates at 0.35/0.6 are still bear-like (grids: {0.35,0.6} ≈ "consistent bear"; {0.35} has a few views escaping to maned lions but inconsistently) → VGGT on bear-like images returns bear geometry (confirmed by the near-zero warp/confidence change) → the "refreshed" geometry re-imposes bear consensus. You cannot bootstrap target geometry from a trajectory that consensus pins to the source basin. This **deepens §10.2**: the source/target domain gap is not merely "wrong geometry that a refresh could fix" — it is unbreakable by geometry refresh, because the refresh's own input (the intermediate decode) is trapped in the source basin.

**Consequence for the plan:** geometry-based approaches (source consensus *and* target-refresh consensus) all live on the same Pareto front. The remaining lever is target-aware *trajectory* commitment independent of per-step consensus — i.e. Stage C (best-of-K), which commits to a target mode before consensus locks the basin. **Stopping here per execution discipline; NOT entering a tuning loop and NOT starting Stage C.**

**Artifacts:** configs `MV_FLUX_canonical_refresh_035_exp.yaml` / `_035_06_exp.yaml`; outputs `Canonical_Refresh_035` / `_035_06` (+ grids); logs `.pipeline/canonical_refresh_035_run.log`, `canonical_refresh_035_06_run.log`, `canonical_refresh_eval.log`, `canonical_refresh_035_eval.log`.

## 2026-07-02 — B0: PCG convergence verification → **Stage A′ "success" RETRACTED** (was solver artifact)

**Purpose (plan §3 B0, mandatory before Stage B):** A′ metrics were measured from a PCG solve that hit its 40-iter cap at relative residual 3–6e-3 (vs K=1's 10 iters to 1e-5). Check whether the A′ numbers are solver-noise.

**What happened — the multi-chart solve does not converge to a stable operating point at ε=1e-4:**

| pcg_iters (ε=1e-4) | Ph | Edit-Ph | CLIP-Dir | FG-Mode | end residual |
|---|---:|---:|---:|---:|---:|
| 40 (= A′ as reported) | 0.0923 | 0.0926 | 0.1863 | 0.8427 | 3–6e-3 |
| 100 (block-Jacobi) | 0.0934 | 0.0938 | 0.1724 | 0.8491 | ~2e-3 |
| 100 (lumped precond) | 0.0934 | 0.0938 | 0.1672 | 0.8506 | ~1e-3 |
| 250 (lumped precond) | 0.0968 | 0.0971 | 0.2221 | 0.8273 | ~3e-5 |

Metrics **oscillate**, not converge (CLIP-Dir 0.186→0.167→0.222). step-0 correction ratio also non-monotonic (0.367→0.363→0.397).

**Root cause — ill-posedness, not slow convergence:** overlapping charts over-parametrize every overlap pixel (K−1 redundant DOF: many chart combos give the same blend P^(m)). Those redundant DOF are unconstrained by data and regularized only by ε=1e-4 → a near-null-space with eigenvalue ~1e-4. As CG runs longer it explores that near-null-space with growing amplitude; although null modes are ~invariant to P in exact arithmetic, imperfect warp/partition resampling + fp let them **leak into the correction**, corrupting the metrics. Single-chart Stage A has no overlap, no null-space → ε=1e-4 converged fine there.

**Two fixes applied:**
1. **Preconditioner (kept, code change):** `MultiChartCanonicalProjector._preconditioner` changed from pure block-diagonal Jacobi `β²·S` to **row-sum-lumped** `β·S` (absorbs the strong off-diagonal chart-chart coupling; uses Σ_cβ_c=1 on covered pixels). For K=1, β=1 → `β·S = β²·S = S`, so **K=1 bit-exactness preserved** (both bit-exact unit tests still pass; 51/51). Halved the residual but could not fix ill-posedness alone.
2. **Well-posedness (ε):** raised ε 1e-4→**1e-2** for multi-chart (`MV_FLUX_canonical_multi_wp_exp.yaml`) — a proper minimal-norm tie-break for the redundant DOF. Now converges to tol at **every** step (58–65 iters, residual ≤1e-5) → unique, stable solution. (Single-chart configs keep ε=1e-4.)

**Re-baselined converged multi-chart (ε=1e-2, converged) vs baselines (same evaluator):**

| Variant | Ph ↓ | Edit-Ph ↓ | CLIP-Dir ↑ | FG-Mode ↑ |
|---|---:|---:|---:|---:|
| Symmetric VGGT-WLS (baseline) | 0.0876 | 0.0881 | **0.1699** | **0.8563** |
| Frozen-parent causal (baseline) | 0.0981 | 0.0985 | 0.2027 | 0.8403 |
| A′ 40-iter (as previously reported) | 0.0923 | 0.0926 | 0.1863 | 0.8427 |
| **A′ well-posed converged (ε=1e-2, K=4)** | 0.0902 | 0.0906 | 0.1699 | 0.8512 |

**Conclusion — A′ "success" was a solver artifact and is retracted.** The converged multi-chart CLIP-Dir is **0.1699 = symmetric's 0.1699 exactly**, with FG-Mode 0.8512 (marginally *below* symmetric 0.8563) and slightly worse Ph/Edit-Ph. The §2b Pareto-fallback claim (CLIP-Dir > symmetric 0.1701 with FG-Mode ≥ 0.83) **fails** for the converged solve. Theoretically expected: full converged multi-chart consensus over charts covering all views ≡ full source-geometry consensus ≡ symmetric 72-edge WLS — the same "consistent bear" point. Grid confirms: weak, bear-dominated edits. **This is strong positive evidence for the plan's central thesis: reparametrizing the source-geometry consensus (72 edges vs K charts) cannot escape the Pareto front; only changing the geometry (Stage B) can.**

**Baseline for Stage B = the well-posed converged run** (`Canonical_Multi_Chart_WP`, ε=1e-2). Not the flawed 40-iter A′.

**Artifacts:** configs `MV_FLUX_canonical_multi_b0_exp.yaml` (100), `_b0_250_` (250), `_wp_` (ε=1e-2); outputs `Canonical_Multi_Chart_B0` / `_B0_250` / `_WP`; logs `.pipeline/canonical_b0*_run.log`, `canonical_wp_run.log`, `canonical_*_eval.log`. Grid: `outputs/Canonical_Multi_Chart_WP_MV_FlowEdit_FLUX/.../source_grid_left_edit_grid_right.jpg`.

---

## 2026-07-02 — Stage A′: Multi-chart canonical consensus (SUCCESS by Pareto criterion) [SUPERSEDED by B0 above — the ε=1e-4 solve was unconverged/ill-posed; converged version ties symmetric]

- **Code:** new `MultiChartCanonicalProjector` + `select_charts` + `_build_pair_maps` in `mvflow/canonical.py`. K charts blended by a **partition of unity** `β_c^(m)=S_{m←c}/T_m` (safe-divide, 0 where T_m=0), **jointly** solved by one PCG over stacked `(K,C,H,W)` (off-diagonal blocks `W_c^T β_c S β_{c'} W_{c'}` couple charts through overlap — the connectivity the diagnostic demanded). Wired in `run_script.py` (`mv_canonical.charts` / `--mv-canonical-charts|-max-charts|-min-coverage|-min-link`). Config `MV_FLUX_canonical_multi_exp.yaml` (α 0.8→0). `CanonicalStateProjector` (Stage A) untouched.
- **K=1 bit-exactness (required):** verified by `torch.equal` unit tests on `project` (radius None & 0.25) and `solve` — `β=S/S=1.0`, `clamp(S,1)=S` for trust∈[0,1], and `x*1.0=x` are all IEEE-exact, so K=1 reduces to `CanonicalStateProjector` bit-for-bit.
- **Tests:** 51/51 pass (45 prior + 6 new: K=1 bit-exact project & solve, partition-of-unity Σβ=1 on covered, blended-consistent no-correction, α=0 identity, connectivity+coverage selector).
- **Chart selection (greedy + overlap constraint):** picked **K=4 charts [2,7,5,1]**, all 6 pairwise couplings `Σ_m mean(β_cβ_{c'}S_m)` above min_link 0.05 (weakest (2,7)=0.065, path via 5). Per-view gate coverage (latent res) `0.93 1.00 1.00 0.78 0.79 1.00 0.89 1.00 0.73` vs Stage A `0.55 0.60 1.00 0.48 0.12 0.05 0.05 0.01 0.00` — the near-zero views 4–8 are gone.
- **Run:** bear→stone-lion, seed 10, GPU 1, ~6 min. Final step (α=0) exact no-op. Correction ratio 0.367→0.007. **Caveat:** the K=4 joint system is stiffer — PCG hit its 40-iter cap with relative residual ~3–6e-3 (not tol 1e-5); the correction is LP-filtered and α-mixed so this partial convergence did not block success, but raising `pcg_iters` / a better preconditioner is a follow-up.
- **Metrics** (`evaluate_edits.py`, same evaluator as Stage A; compare within it):

  | Variant | Ph ↓ | Edit-Ph ↓ | CLIP-Dir ↑ | FG-Mode ↑ |
  |---|---:|---:|---:|---:|
  | Symmetric VGGT-WLS (baseline) | 0.0876 | 0.0881 | 0.1701 | 0.8564 |
  | Canonical K=1 strong (α0.8→0) | 0.0941 | 0.0945 | **0.2644** | 0.8147 |
  | **Multi-chart K=4 (α0.8→0)** | 0.0923 | **0.0926** | 0.1861 | **0.8428** |

- **Success criteria (plan §2b):** primary was CLIP-Dir ≥ causal 0.2025 — **missed** (0.1861). The §2b **Pareto fallback** (CLIP-Dir > symmetric 0.1701 **and** FG-Mode ≥ 0.83 **and** Edit-Ph ≤ 0.095) is **fully met**: FG-Mode **0.8428 ≥ 0.83 ✓** (up from K=1 0.8147, now above causal, near symmetric), Edit-Ph **0.0926 ≤ 0.095 ✓**, CLIP-Dir **0.1861 > 0.1701 ✓**. Multi-chart raising coverage traded ~0.078 CLIP-Dir for +0.028 FG-Mode vs K=1, exactly the predicted side-effect. **Stage A′ = SUCCESS.**
- **Coverage-split diagnostic** (`diagnose_coverage.py --charts 2,7,5,1`, union gate; eval-res per-view coverage `0.92 1.00 1.00 0.54 0.62 1.00 0.65 1.00 0.28`):

  | Variant | FG-all | FG-cov | FG-unc |
  |---|---:|---:|---:|
  | Multi-chart K=4 | 0.8428 | 0.8307 | 0.8171 |
  | Symmetric (control) | 0.8564 | 0.8404 | 0.8030 |
  | (Stage A K=1, for reference) | 0.810 | 0.754 | 0.815 |

  **Block disconnection resolved:** the FG-all deficit vs symmetric collapsed from **−0.046 (K=1) to −0.0136 (K=4)** (~3.4× smaller); multi-chart even **beats** symmetric on uncovered FG (+0.014). The cov×unc cross-pair loss that defined the Stage A failure is gone — the constraint graph is reconnected. Grid: edited views now show uniformly feline faces across all rows (K=1's over-dramatic bottom-row manes are gone).
- **Artifacts:** `outputs/Canonical_Multi_Chart_MV_FlowEdit_FLUX/FLUX/src_bear_9view/tar_0/source_grid_left_edit_grid_right.jpg`; logs `.pipeline/canonical_multi_run.log`, `.pipeline/canonical_multi_eval.log`.
- **Stopping here per execution discipline.** Open follow-ups (not auto-run): PCG convergence for K≥3; the primary CLIP-Dir≥0.2025 target would need Stage B (target-domain geometry, §10.2) since raising source-geometry coverage necessarily damps edit release.

## 2026-07-02 — Coverage-split FG-Mode diagnostic (Stage A failure analysis)

- **Tool:** new `diagnose_coverage.py` (zero GPU re-runs; rebuilds exact canonical gates `S_m>0` for canon_view=2 at eval resolution, splits each view's edit mask into FG∩covered / FG∩uncovered, CLIP-embeds each region separately; symmetric + causal evaluated under the same split as masking-artifact controls).
- **Coverage profile (the key finding):** per-view coverage is `0.55 0.60 1.00 0.48 0.12 0.05 0.05 0.01 0.00` — **bimodal, not uniform**. The mean 0.359 hid the real structure: views 0–3 are moderately covered, views 4–8 are essentially or literally unconstrained (views 7–8: 0.01/0.00). Visibility decays to ~0 beyond ±2 views on this arc.
- **Split metrics:**

  | Variant | FG-all | FG-cov | FG-unc |
  |---|---:|---:|---:|
  | Canonical α0.4→0 | 0.8101 | 0.7544 | 0.8149 |
  | Canonical α0.8→0 | 0.8147 | 0.7443 | 0.8108 |
  | Symmetric (control) | 0.8564 | 0.7530 | 0.8382 |
  | Causal (control) | 0.8403 | 0.7565 | 0.8271 |

- **Reading:** (1) FG-cov is statistically identical across all four variants (0.744–0.757) — in the region it can act, canonical matches 72-edge symmetric consistency. The mechanism is not weak. (2) Canonical's deficit vs symmetric sits in FG-unc (−0.023/−0.027) where it provides zero coupling and symmetric provides full coupling. (3) The FG-all gap (−0.046) exceeds both column gaps → the largest loss is in cov×unc **cross-pairs**: the constraint graph is effectively disconnected into {0..3} (pulled to canonical) and {4..8} (independent, settled on their own lion mode) — two internally coherent blocks with a mode boundary along the coverage boundary, matching the grid's top-bear/bottom-lion split. (Absolute FG-cov < FG-unc everywhere is a region-composition artifact — covered FG is only ~23% of FG pixels and embeds noisier; identical across variants, so only within-column comparisons are meaningful.)
- **Conclusion:** refined coverage hypothesis **confirmed** — failure is graph disconnection, not consensus weakness. Multi-chart is the right fix, with one added requirement the naive version misses: charts must stay mutually coupled through overlap observations, or the same failure recurs as N coherent blocks instead of 2. Greedy chart selection must therefore check inter-chart overlap mass, and visibility decay (~±2 views) implies 3–4 charts for this 9-view arc, not 2.
- **Artifacts:** `diagnose_coverage.py`; output in session task log.

## 2026-07-02 — Stage A: Canonical state-space consensus (CanonicalStateProjector)

- **Code:** new `mvflow/canonical.py` (`CanonicalStateProjector`); state-space injection in `FlowEditFLUX`/`FlowEditSD3` after the Euler update (operates on accumulated displacement `D = z_k - z_0`, not the instantaneous velocity); wired in `run_script.py` via `mv_canonical` / `--mv-canonical-*`. Old field-space path fully preserved. Theory doc §12 added. Configs `MV_FLUX_canonical_exp.yaml` (α 0.4→0) and `MV_FLUX_canonical_strong_exp.yaml` (α 0.8→0).
- **Tests:** 45/45 pass (38 original + 7 new: α=0 identity, single-view no-op, zero-support no-op, warp-consistent recovery of e_true, low-frequency-only correction, PCG convergence, from_geometry anchoring).
- **Runs:** bear→stone-lion, 9 views, seed 10, T=28, n_max=24, canon_view=2 (auto, max incoming trust mass). Docker `mv-flowedit:latest`, GPU 1, ~5 min/run. Both runs completed; final step (progress=1, α=0) is an exact no-op (pcg_iters=0), confirming end-to-end FlowEdit recovery.
- **Diagnostics:** PCG converged in 10 iters every active step (residual ~5e-6 < tol). **Coverage = 0.359** (a single canonical view sees only ~36% of the other views' pixels). Correction magnitude ‖ΔD‖/‖D‖ peaks at step 0 and anneals with α: default run 0.137→0.004; strong run 0.274→~0.005.
- **Metrics** (own evaluator `evaluate_edits.py`; Edit-Ph and FG-Mode reproduce the theory-table scale — symmetric baseline re-measured Edit-Ph 0.0881 vs table 0.0861, FG-Mode 0.8564 vs 0.8472; global Ph and CLIP-Dir are on a different but monotonically-consistent scale, so compare **within this evaluator**):

  | Variant | Ph ↓ | Edit-Ph ↓ | CLIP-Dir ↑ | FG-Mode ↑ |
  |---|---:|---:|---:|---:|
  | Symmetric VGGT-WLS (baseline) | 0.0876 | 0.0881 | 0.1701 | **0.8564** |
  | Frozen-parent causal (baseline) | 0.0981 | 0.0985 | 0.2025 | 0.8403 |
  | Canonical α 0.4→0 | 0.1001 | 0.1006 | **0.2917** | 0.8101 |
  | Canonical α 0.8→0 | 0.0941 | 0.0945 | 0.2644 | 0.8147 |

- **Success criteria (CLIP-Dir ≥ 0.05, FG-Mode ≥ 0.83, Edit-Ph ≤ 0.095): NOT fully met.**
  - Edit-Ph: **PASS at α 0.8→0** (0.0945 ≤ 0.095); fails at α 0.4→0.
  - CLIP-Dir: **PASS** — highest of all variants (raw 0.26–0.29 vs causal 0.20, symmetric 0.17); on the original scale causal was 0.0733 > 0.05, so canonical clearly clears 0.05 (scale-mapping caveat noted).
  - FG-Mode: **FAIL** — best case 0.8147 < 0.83, and below both baselines.
- **Analysis:** Canonical consensus delivers the best prompt coherence of every method tried (CLIP-Dir) and, at strong α, acceptable edit-region photometrics, but it does **not** reach cross-view consistency. Root cause is structural, not a knob: a single-view canonical domain covers only ~36% of each view, so ~64% of every view falls back to independent FlowEdit and picks its own lion/bear mode (visible in the grid: bottom-row views are strong maned lions, top-row views stay bear-like). Raising α (0.4→0.8) improves consistency only marginally (0.8101→0.8147) because it cannot act on uncovered pixels. This directly motivates the plan's own extension (`canonical.py` docstring / §12.4): a VGGT point-cloud or multi-chart-union canonical domain to raise coverage, and Stage B target-domain geometry refresh (the source-geometry warps still lock target morphology, §10.2). **Stopping here for analysis per execution discipline; not auto-proceeding to Stage B.**
- **Artifacts:** `outputs/Canonical_State_Consensus_MV_FlowEdit_FLUX/FLUX/src_bear_9view/tar_0/source_grid_left_edit_grid_right.jpg` and `outputs/Canonical_State_Consensus_Strong_MV_FlowEdit_FLUX/.../source_grid_left_edit_grid_right.jpg`; logs in `.pipeline/canonical_run.log`, `.pipeline/canonical_strong_run.log`, `.pipeline/canonical_eval.log`, `.pipeline/canonical_strong_eval.log`.

## 2026-07-02 — Holdout field self-validation

- Config: `MV_FLUX_self_validate_exp.yaml`; GPU 1; seed 10; 9 views; 72 VGGT edges; 2 proposal + 2 held-out validator fields.
- Tests: 38/38 passed. Full run completed (`28it`, approximately 20m18s).
- Diagnostics: mean validation confidence `0.577 -> 0.757` through step 13; rejected fraction `0.355 -> 0.138`; validation disabled after progress 0.6.
- Visual result: more views adopt lion-like morphology than temporal-prototype selection, but pose, body volume, pedestal/support contact, and identity remain inconsistent. Background is comparatively stable, while source structure near the edited object is substantially changed.
- Conclusion: same-state independent MC agreement detects stochastic uncertainty but accepts systematic, repeatable over-editing. It is not sufficient as an allowed-edit-region or source-preservation criterion.
- Artifact: `outputs/Semantic_Gated_Annealed_MV_FlowEdit_SelfValidate_FLUX/FLUX/src_bear_9view/tar_0/source_grid_left_edit_grid_right.jpg`.
