5
2
0
2

p
e
S
0
2

]

V
C
.
s
c
[

2
v
3
6
3
2
0
.
8
0
5
2
:
v
i
X
r
a

Optimal Transport for Rectified Flow Image Editing: Unifying Inversion-Based
and Direct Methods

Marian Lupas¸cu1
marianlupascu15@gmail.com
1Department of Computer Science, University of Bucharest, Romania

Mihai Sorin Stupariu1
stupariu@fmi.unibuc.ro

Figure 1. Transport-guided rectified flow editing enables image modifications across both paradigms. Our framework enhances
inversion-based and inversion-free methods, applying prompt-based transformations without fine-tuning. We demonstrate cross-species
edits for a cat (“lion”, “origami cat”) and attribute edits for a face (“girl”, “smiling cartoon”), while preserving structure.

Abstract

Image editing in rectified flow models remains challenging
due to the fundamental trade-off between reconstruction fi-
delity and editing flexibility. While inversion-based meth-
ods suffer from trajectory deviation, recent inversion-free
approaches like FlowEdit offer direct editing pathways but
can benefit from additional guidance to improve structure
preservation.
In this work, we demonstrate that optimal
transport theory provides a unified framework for improv-
ing both paradigms in rectified flow editing. We introduce a
zero-shot transport-guided inversion framework that lever-
ages optimal transport during the reverse diffusion pro-
cess, and extend optimal transport principles to enhance
inversion-free methods through transport-optimized veloc-
ity field corrections.
Incorporating transport-based guid-
ance can effectively balance reconstruction accuracy and

editing controllability across different rectified flow edit-
ing approaches. For inversion-based editing, our method
achieves high-fidelity reconstruction with LPIPS scores of
0.001 and SSIM of 0.992 on face editing benchmarks, ob-
serving 7.8% to 12.9% improvements over RF-Inversion on
LSUN datasets. For inversion-free editing with FlowEdit
on FLUX and Stable Diffusion 3, we demonstrate consis-
tent improvements in semantic consistency and structure
preservation across diverse editing scenarios. Our seman-
tic face editing experiments show an 11.2% improvement
in identity preservation and enhanced perceptual quality.
The unified optimal transport framework produces visually
compelling edits with superior detail preservation across
both inversion-based and direct editing paradigms. Code
is available for RF-Inversion and FlowEdit at https:
//github.com/marianlupascu/OT-RF

(a) Ref. content(b) Ref. content(b) Ref. style“a girl”“a panda”“an anime illustration”“a raccoon”“smiling cartoon”“angry cartoon”“girl”“young boy+glasses”“sleeping cat”“origami cat”“lion”“tiger” 
 
 
 
 
 
1. Introduction

Rectified flow (RF) models [13, 26] achieve high-quality
text-to-image generation with computational advantages
over diffusion models [19, 41], as demonstrated by systems
like FLUX [24] or Stable Diffusion 3 [12]. However, effec-
tive image editing in rectified flows remains challenging,
requiring either mapping real images back to editable latent
representations through inversion, or developing principled
direct editing approaches that bypass inversion altogether.

Image inversion in rectified flows presents unique chal-
lenges compared to diffusion models. The deterministic
nature of RF trajectories eliminates stochastic regulariza-
tion that aids diffusion model inversion [19], leading to tra-
jectory deviation during the inversion process. Small nu-
merical errors compound across the deterministic flow path,
causing inverted latents to drift from semantically meaning-
ful representations [42]. This creates a trade-off: methods
preserving reconstruction fidelity produce latents resistant
to editing, while approaches enabling modification intro-
duce visual artifacts. Existing RF inversion approaches like
DDIM inversion [41] adapted to rectified flows accumulate
discretization errors, while optimization-based methods like
Null-Text Inversion [32] require expensive test-time com-
putation that contradicts RF efficiency advantages.

Recent work has proposed inversion-free alternatives to
address these limitations. FlowEdit [22] constructs di-
rect pathways between source and target image distribu-
tions, bypassing the problematic inversion step entirely.
While this approach achieves improved structural preserva-
tion compared to inversion-based methods, it lacks princi-
pled guidance mechanisms for trajectory optimization, po-
tentially leading to suboptimal editing paths and semantic
inconsistencies in complex transformations.

Optimal transport theory provides a mathematical frame-
work for establishing principled pathways between prob-
ability distributions.
Integration with generative models
has enhanced training stability and sample quality through
Wasserstein GANs [2, 14] and neural optimal transport [21].
The Wasserstein distance provides natural alignment with
perceptual similarity through geometric structure preserva-
tion [35], making it well-suited for semantic image editing
applications across different editing paradigms.

We introduce a unified framework that leverages opti-
mal transport theory to improve rectified flow editing across
both paradigms. For inversion-based methods, we propose
transport-guided trajectory optimization through principled
transport corrections. For inversion-free methods, we en-
hance FlowEdit with optimal transport guidance for im-
proved semantic consistency.

Our main contributions are:

(i) A theoretical frame-
transport distances to RF edit-
work linking optimal
(ii)
ing quality across different editing approaches;
Transport-guided inversion with adaptive scheduling for op-

timal reconstruction-editability trade-offs; (iii) Transport-
enhanced FlowEdit with improved pathway optimization
and structural preservation; (iv) Comprehensive evaluation
across FLUX [24] and Stable Diffusion 3 [12], demon-
strating consistent improvements in both paradigms; (v)
Training-free methods preserving rectified flow computa-
tional efficiency [26, 27].

2. Related Work

Inversion-Based Image Editing. Early inversion methods
like DDIM (Denoising Diffusion Implicit Models) inver-
sion [41] encounter linear approximation errors and recon-
struction challenges. DDPM Inversion [45] achieves im-
proved reconstruction through exact inversion but with in-
creased computational cost. Null-text inversion (NTI) [32]
combines pivotal inversion with test-time optimization to
improve reconstruction accuracy, often paired with Prompt-
to-prompt (P2P) [16] for cross-attention control during edit-
ing. However, NTI requires expensive optimization proce-
dures that contradict efficiency goals.

Training-Free Non-Attention Methods. SDEdit [30]
approaches editing through noise addition and denoising
but suffers from limited control over semantic modifica-
tions. LEDITS++ [5] utilizes perfect inversion with DPM-
Solver++ and implicit masking for semantic grounding,
achieving efficient editing without requiring training or op-
timization while supporting multiple simultaneous edits.
Direct Inversion [20] introduces disentangled branches for
better editability-fidelity trade-offs. These methods avoid
the computational overhead of attention manipulation while
maintaining editing flexibility.

Attention-Based Editing Methods.

Foundational
attention-based methods manipulate attention mechanisms
for precise semantic control. Prompt-to-Prompt (P2P) [16]
enables cross-attention control by injecting attention maps
during diffusion, allowing token-level editing without pixel-
space specifications. MasaCtrl [8] performs tuning-free mu-
tual self-attention control for consistent image synthesis and
editing. Plug-and-Play (PnP) [29] features spatially-aware
attention control, while StyleAligned [18] ensures style
consistency across generated image sets through shared at-
tention mechanisms. These methods achieve fine-grained
semantic control but often require complex attention pro-
cessors and may not transfer seamlessly across different
model architectures.

Training-Based Methods. Some approaches require
model retraining or fine-tuning for editing capabilities. In-
structPix2Pix [7] learns to follow text-based editing in-
structions through supervised training on image-edit pairs,
achieving strong semantic control but requiring substantial
computational resources. While effective, these approaches
lack the flexibility and efficiency of training-free methods
for diverse editing scenarios.

Figure 2. Unified optimal transport framework for rectified flow editing. (a) Standard RF inversion maps source image zsrc
0 to noise,
then generates ztar
0 via reverse denoising, suffering from trajectory deviation that causes drift from source manifold (green) toward target
manifold (purple). (b) Transport-guided inversion (RF-Inversion+OTC) incorporates transport directions dOT (cyan arrows) and reference
t as trajectory constraints, ensuring denoising paths follow transport geodesics. (c) FlowEdit constructs direct pathways zFE
velocities vref
t
between distributions without inversion but lacks principled trajectory optimization. (d) Transport-enhanced FlowEdit (FlowEdit+OTC)
augments velocity fields with transport guidance dOT (magenta arrows), creating enhanced velocities venh with pathway optimization. Both
enhanced methods produce ˆz0 closer to the source manifold structure while achieving target semantic alignment, demonstrating superior
structure preservation compared to baselines. OTC denotes Optimal Transport Coupling. Visualization approach inspired from [22].

Rectified Flows and Flow-Based Models. Rectified
flows [26] introduced neural ODEs with straight-line tra-
jectories and reflow procedures for single-step genera-
tion. Flow Matching [25] provided simulation-free train-
ing for continuous normalizing flows with optimal trans-
port
interpolation, while subsequent work includes In-
staFlow [27] for one-step text-to-image generation and scal-
ing approaches [13] for high-resolution synthesis. Recent
developments [11, 46] explore controlled ODEs, though
principled frameworks for optimal trajectory optimization
remain an active research area.

Flow-Based Image Editing. Recent work has proposed
flow-specific editing methods that
leverage the unique
properties of rectified flows. For rectified flows specif-
ically, RF-Inversion [38] employs LQR (linear–quadratic
regulator) formulations for optimal control, but still faces
trajectory deviation challenges inherent to deterministic
flow paths. FlowEdit [23] constructs direct pathways be-
tween source and target image distributions, achieving im-
proved structural preservation compared to inversion-based
methods through lower transport costs. The approach
FlowChef [34] proposes vector field steering for controlled
rectified flow generation, addressing inverse problems and
editing through gradient-free trajectory modification. While
FlowChef demonstrates effective control mechanisms, our
approach differs by leveraging optimal transport theory
to provide mathematically principled guidance, specifi-
cally targeting inversion quality and trajectory optimiza-
tion rather than general controlled generation. While these
methods demonstrate effective control mechanisms, they
lack principled theoretical foundations for trajectory opti-
mization, potentially leading to suboptimal editing paths in
complex transformations.

Optimal Transport in Generative Models. Optimal
transport (OT) integration has enhanced training stabil-

ity and sample quality in generative models. Wasser-
stein GANs [2, 14] demonstrated OT’s utility in adversar-
ial training, while neural optimal transport [21] enabled
scalable computation using neural networks as transport
plan approximators. The Wasserstein distance aligns with
perceptual similarity through geometric structure preserva-
tion [35], making it well-suited for semantic image editing
applications. Our work leverages optimal transport theory
to provide principled guidance for both inversion-based and
inversion-free rectified flow editing approaches.

3. Approach

Our key insight is that optimal transport theory provides a
unified mathematical framework for both inversion-based
and inversion-free rectified flow editing without requiring
model retraining. We propose a comprehensive approach
that leverages transport-optimal trajectories:
the Optimal
Transport Inversion Pipeline for inversion-based editing,
and Transport-Enhanced FlowEdit for direct editing ap-
proaches. Figure 2 illustrates our unified framework, con-
trasting standard methods with our transport-enhanced vari-
ants across both editing paradigms.

3.1. Overview

Modern rectified flow (RF) models like FLUX [24] estab-
lish deterministic mappings that transform pure Gaussian
noise zT ∼ N (0, I) into data samples z0 via straight-
line trajectories in the latent space. While this deter-
ministic framework offers computational advantages, both
inversion-based and direct editing approaches face trajec-
tory optimization challenges.
Inversion methods suffer
from trajectory deviation when recovering noise initializa-
tion zT from a given sample z0, while direct methods like
FlowEdit [23] lack systematic optimization for pathway
construction between source and target distributions.

𝒩0,𝕀𝑧!"#$𝑧!%&#𝑧%"#$𝑧%%&#𝑧!"#$𝑧!%&#𝑧%"#$𝑧%%&#𝑣%#'(𝑣%%&#𝑧%	𝑧!' 𝑧*%&#𝑧*"#$𝒩0,𝕀 𝑧*%&#𝑧*"#$(a) Editing by ODE Inversion(b) Transport-Guided Editing by ODE Inversion (RF-Inversion+OTC)−𝑣%%&#𝑣%#'(𝑣!"#$−𝑣!!%"𝑣+,𝑣'-.%	𝑑/0𝑧%1∆%	𝒩0,𝕀𝑧!"#$𝑧̂%"#$𝑧̂%%&#(c) Editing by Inversion-Free (FlowEdit)(d) Transport-Guided Editing by Inversion-Free (FlowEdit+OTC)𝑧%,3𝑧*,3𝑣%"#$𝒩0,𝕀𝑧!"#$𝑧!,3𝑧̂%"#$𝑧̂%%&#𝑧%,3𝑧*,3𝑣%"#$𝑣%%&#𝑣%∆𝑑/0𝑣'-.%	𝑧̂!,3𝑧!,3We address these limitations by incorporating opti-
mal transport (OT) theory [2, 44] to compute minimal-
cost transformations between probability distributions. For
inversion-based editing, our method ensures that inversion
trajectories approximate geodesics in transport space, pre-
serving structural coherence and semantic relationships.
For direct editing, we enhance FlowEdit’s pathway con-
struction with transport-theoretic optimization to improve
semantic consistency and reduce trajectory deviation. Both
approaches maintain the computational efficiency of recti-
fied flows while achieving mathematical control.

3.2. Motivation: Why Optimal Transport?

Both inversion-based and direct rectified flow editing meth-
ods face similar fundamental challenges. Recent theoretical
analysis [15, 25] reveals that rectified flows do not inher-
ently follow optimal transport paths. For inversion meth-
ods, the straight trajectories that make RFs efficient for gen-
eration are problematic during inversion, where semantic
structure preservation is crucial. For direct methods like
FlowEdit, while the approach constructs shorter paths be-
tween source and target distributions, these paths lack theo-
retical foundation, potentially leading to suboptimal trajec-
tories in complex transformations [22].

In practice, both paradigms manifest trajectory devi-
ation—small errors compound over the denoising pro-
cess, leading to semantic drift and structural inconsisten-
cies [38, 46]. Optimal transport provides the missing theo-
retical grounding for both approaches. By computing trans-
port maps between distributions, we obtain globally optimal
paths that minimize displacement while preserving mea-
sure [43], ensuring transformations follow efficient paths in
the latent space while maintaining structural coherence.

3.3. Efficient Transport Direction Computation

Exact optimal transport computation scales poorly with
dimensionality, requiring expensive iterative solvers [10].
However, we can avoid this computational bottleneck by
exploiting the Brenier map property [6]: for quadratic costs
between Gaussian-like distributions, optimal transport di-
rections admit closed-form solutions. This assumption is
well-justified for rectified flow latent spaces, which exhibit
approximately Gaussian structure due to the diffusion pro-
cess initialization and the central limit behavior of high-
dimensional embeddings.
We define dOT as:

dOT(zt, ztarget, t) =

ztarget − zt
max(T − t, δ)

(1)

where δ = 0.01 prevents numerical instabilities near the
endpoint t = T . We use Wasserstein-2 distances as they
naturally align with the quadratic cost structure of recti-
fied flows and provide closed-form solutions for Gaussian-
like latent distributions. For Wasserstein-2 distances with

quadratic cost c(zt, ztarget) = ∥zt − ztarget∥2, the gradient of
the transport functional is exactly the displacement vector
ztarget − zt [6, 44]. This eliminates iterative optimization,
reducing computational complexity from O(n3) for general
optimal transport to O(n) for our closed-form approach.

The temporal scaling 1/(T − t) serves two purposes: it
intensifies transport guidance as we approach the denoising
endpoint where reconstruction fidelity is most critical, and it
maintains consistency with geodesic flow theory in Wasser-
stein space [1]. For numerical stability, we apply gradient
clipping ∥dOT∥2 ≤ τ with τ = 10.0, chosen to prevent
transport directions from overwhelming the rectified flow
velocity while preserving meaningful optimization.

3.4. Transport-Guided Inversion

The denoising process exhibits different
requirements
across timesteps. Early stages (t ≈ T ) prioritize global
structure preservation during noise removal, while later
stages (t ≈ 0) require precise semantic alignment with
prompt conditioning. We model
this temporal evolu-
tion through an adaptive weighting schedule: α(t) =
(cid:1), where S implements cosine annealing:
β0 · S (cid:0) T −t
T
(cid:16)
S(s) = 1
· π
1 + cos
. Cosine anneal-
2
ing [28] provides several advantages over linear or expo-
Its smooth, differentiable profile pre-
nential schedules.
vents sudden changes in transport guidance that could
destabilize the denoising trajectory. The convex-concave
shape naturally concentrates transport
influence during
early timesteps when structural preservation is most impor-
tant, then smoothly transitions to prompt-dominated guid-
ance as fine details emerge.

(cid:17)
ϕ , 1

min

(cid:16) s

(cid:17)(cid:17)

(cid:16)

The phase parameter ϕ ∈ [0, 1] controls the temporal
scope of transport intervention. Smaller values (ϕ < 0.3)
concentrate transport guidance to early timesteps, while
larger values (ϕ > 0.7) extend transport influence through-
out the denoising process. The base strength parameter β0
determines the maximum transport influence. Values below
0.1 provide insufficient guidance for trajectory correction,
while values above 1.0 can overpower the RF dynamics.

3.5. Transport-Guided FlowEdit

FlowEdit constructs direct pathways between source and
target distributions by computing velocity differences dur-
ing the forward process [22]. We enhance this approach by
incorporating optimal transport guidance to improve path-
way optimization and semantic consistency.

The enhanced FlowEdit process modifies the original
FlowEdit velocity computation according to the formula
venh(zt, t) = vFE(zt, t) + γ(t) · dOT(zt, ztarget, t), where
vFE represents the original FlowEdit velocity difference
(vtar − vsrc), and γ(t) is the transport guidance weight.

Algorithm 1 Transport-Guided RF Inversion

1: Input: Source image x0, target image xtarget, target
prompt p, RF model vθ, guidance strength η, phase pa-
rameter ϕ, transport strength β0

2: Output: Edited image ˆx0
3: z0 ← Encode(x0)
4: ztarget ← Encode(xtarget)
5: zT ← RFInvert(z0, vθ)
6: for t = T to 0 step −∆t do
vtar ← vθ(zt, t, p)
7:
vref ← vθ(zt, t, ∅, z0)

8:

velocity

▷ Encode to latent space
▷ Encode to latent space
▷ Standard inversion

▷ Velocity with target prompt
▷ Reference-conditioned

9:

10:

11:

vRF ← vtar + η · (vref − vtar) ▷ Controller guidance
dOT ← ztarget−zt
▷ Transport direction
α ← β0 · S (cid:0) T −t
▷ Adaptive strength
venh ← vRF + α · clip(dOT, τ ) ▷ Combined velocity
▷ Euler integration
zt−∆t ← zt + ∆t · venh

max(T −t,δ)
(cid:1)

T

12:
13:
14: end for
15: ˆx0 ← Decode(z0)

▷ Decode result

Algorithm 2 Transport-Enhanced FlowEdit

1: Input: Source image x0, source prompt psrc, target
prompt ptar, RF model vθ, transport strength βOT, steps
T

▷ Initialize editing trajectory

2: Output: Edited image ˆx0
3: zsrc ← Encode(x0)
4: zT ← zsrc
5: for t = T to 0 step −∆t do
6:
7:
8:
9:
10:

▷ Forward diffusion
▷ FlowEdit coupling

ϵ ∼ N (0, I)
zsrc
t ← (1 − t) · zsrc + t · ϵ
t ← zt + zsrc
ztar
t − zsrc
vsrc ← vθ(zsrc
, t, psrc)
t
vtar ← vθ(ztar
t , t, ptar)
▷ Original FlowEdit velocity
vFE ← vtar − vsrc
dOT ← ztar
t −zsrc
▷ Transport direction
t
max(T −t,δ)
(cid:1)
γ ← βOT · S (cid:0) t
▷ Adaptive transport weight
venh ← vFE + γ · clip(dOT, τ ) ▷ OT-enhanced vel.
▷ ODE integration
zt−∆t ← zt + ∆t · venh

T

11:

12:

13:
14:
15:
16: end for
17: ˆx0 ← Decode(z0)

▷ Decode result

3.6. Integration with Rectified Flow Models

Our transport optimization framework integrates seamlessly
into existing RF pipelines through velocity field modifi-
cations. For inversion-based methods, transport operates
as an additive correction during reverse denoising (Algo-
rithm 1). For FlowEdit enhancement, transport optimiza-
tion is incorporated during the forward pathway construc-
tion phase (Algorithm 2). Both approaches maintain the
deterministic properties of rectified flows while providing

systematic trajectory optimization. The unified transport
direction computation ensures consistency across meth-
ods, while adaptive scheduling allows each approach to
leverage transport theory according to its specific require-
ments—inversion methods prioritize early structural preser-
vation, while FlowEdit benefits from early pathway op-
timization with gradual transition to model-driven refine-
ment. We consistently set xtarget = x0 for inversion meth-
ods, which preserves original content and ensures trans-
port maps guide trajectories toward semantically meaning-
ful representations without corrupting fine details.

4. Experimental Evaluation

We evaluate our unified optimal transport framework across
both inversion-based and inversion-free rectified flow edit-
ing paradigms. Our experiments demonstrate significant
improvements over existing methods through three objec-
tives:
(i) pure reconstruction quality, (ii) reconstruction
from corrupted inputs, and (iii) controlled semantic modi-
fications with structure preservation.

4.1. Experimental Setup

Datasets and Tasks. We evaluate on three established
benchmarks: LSUN-Bedroom [47], LSUN-Church [47],
and SFHQ [3]. For stroke-to-image reconstruction, we fol-
low Meng et al. [30] to generate stroke paintings with struc-
tural information but substantial corruption. Semantic edit-
ing focuses on facial modifications including expression
changes, age progression, and accessory addition/removal.
All experiments use FLUX and Stable Diffusion 3 (SD3)
as base rectified flow models with 28 denoising steps for
FLUX and 50 denoising steps for SD3.

Evaluation Metrics. We employ task metrics: For re-
construction (null prompt evaluation), we use LPIPS [49],
SSIM [48], PSNR, face recognition distance [39], and
CLIP-I [36]. For stroke-to-image reconstruction, we use
L2 distance, PSNR, and KID [4]. For semantic editing,
we use face recognition distance for identity preservation,
DINO score [9] for structural coherence, CLIP-T [36] for
text–image alignment, and CLIP-I for visual quality.

[17]),

(RF-Inversion [38]),

Baselines. We compare against representative meth-
ods across both paradigms: optimization-free approaches
(SDEdit
[31], DDIM Inversion [40]), optimization-
based methods (Null-Text Inversion [33], NTI+Prompt-
to-Prompt
inversion-based rectified flow meth-
and inversion-free methods
ods
(FlowEdit [23] on both SD3 and FLUX). We evaluate
both baseline methods and our transport-enhanced vari-
ants: RF-Inversion+OTC (Optimal Transport Coupling) for
inversion-based editing and FlowEdit+OTC for inversion-
free editing. All implementations follow original protocols
with optimized hyperparameters.

Figure 3. Qualitative comparison across editing paradigms. Reconstruction results for two subjects across inversion-based methods (RF-
Inversion, RF-Inversion+OTC) and inversion-free methods (FlowEdit variants on SD3 and FLUX, with and without OTC enhancement).

Figure 4. Stroke-to-image reconstruction across editing paradigms. Top row: reconstruction results using null prompts across all
evaluated methods. Bottom row: reconstruction results when the editing prompt “a photo-realistic picture of a bedroom” is applied. Com-
parison includes baseline methods (SDEdit, DDIM Inversion, NTI+P2P), inversion-based methods (RF-Inversion, RF-Inversion+OTC),
and inversion-free methods (FlowEdit variants on SD3 and FLUX, with and without OTC enhancement).

4.2. Reconstruction Performance

Table 1 presents reconstruction quality across both edit-
ing paradigms. For inversion-based methods, our trans-
port guidance achieves improvements: RF-Inversion+OTC
shows LPIPS score of 0.001 vs 0.135 for baseline RF-
Inversion, SSIM of 0.992 vs 0.833, PSNR of 40.71 vs 32.58
dB, and face recognition distance of 0.112 vs 0.387.

For

inversion-free methods,

transport enhancement
provides consistent
improvements across architectures.
FlowEdit (FLUX)+OTC demonstrates significant gains:
LPIPS improves from 0.096 to 0.001, SSIM from 0.879
to 0.993, PSNR from 24.26 to 40.65 dB, and face recog-
nition distance from 0.304 to 0.113. FlowEdit (SD3) shows
more modest improvements as the baseline already achieves
high quality (PSNR 40.78 dB), with our enhancement main-
taining this performance while providing marginally bet-
ter identity preservation. Figure 3 illustrates these find-
ings—readers should examine fine details for inversion-
based comparisons, while FlowEdit differences are particu-
larly evident in FLUX variants, consistent with the substan-
tial quantitative improvements shown in the Table 1.

4.3. Stroke-to-Image Reconstruction

Table 2 presents comprehensive comparison across edit-
ing paradigms using prompts “a photo-realistic picture of a

For

editing,

inversion-based

bedroom/church”. Our transport enhancements consistently
improve both inversion-based and inversion-free methods.
RF-Inversion+OTC
achieves 7.8% L2 distance reduction on LSUN-Bedroom
(from 82.55 to 76.10) and 12.9% improvement on LSUN-
Church (from 80.35 to 69.97). For inversion-free editing,
FlowEdit+OTC variants show systematic improvements:
FlowEdit (FLUX)+OTC reduces L2 distance from 61.51
to 57.61 on LSUN-Bedroom and from 60.76 to 57.43 on
LSUN-Church, while maintaining competitive KID scores.
Notably, FlowEdit baselines generally outperform
inversion-based methods in stroke-to-image tasks, consis-
tent with FlowEdit’s design for direct pathway construction.
However, our transport enhancements provide benefits to
both paradigms, with strong improvements for architectures
that initially struggle with trajectory optimization.

4.4. Semantic Editing Performance

Table 3 presents facial editing results across both editing
paradigms. Our transport enhancements provide consistent
improvements regardless of the base method architecture.

For

inversion-based methods, RF-Inversion+OTC
achieves face recognition distance of 0.395 vs 0.441 for
RF-Inversion (10.4% improvement) and CLIP-I similarity
of 0.910 vs 0.895 (1.7% improvement). For inversion-free
methods, FlowEdit+OTC variants maintain the superior

OriginalRF-InversionRF-Inversion + OTCFlowEdit(FLUX)FlowEdit(FLUX) + OTCFlowEdit(SD3)FlowEdit(SD3) + OTCStroke InputSDEditDDIMNTINTI+P2PRF-InversionEditingInversionRF-Inversion+OTCFlowEdit(SD3)FlowEdit(SD3)+OTCFlowEdit(FLUX)FlowEdit(FLUX)+OTCFigure 5. Editing method comparison. Results on LSUN-Bedroom (top) and LSUN-Church (bottom) datasets. Comparison includes
baseline methods and our transport-enhanced variants: RF-Inversion+OTC for inversion-based editing and FlowEdit+OTC for inversion-
free editing across SD3 and FLUX models. For FlowEdit, the source prompt is “a sketchy picture of a bedroom/church” and the target
prompt is “a photo-realistic picture of a bedroom/church”.

Figure 6. Semantic editing comparison across editing paradigms. Using the prompt “face of a man/woman wearing glasses”, we
evaluate accessory integration while preserving facial identity across three subjects. Comparison includes baseline methods (SDEdit,
DDIM Inversion, NTI+P2P), inversion-based methods (RF-Inversion, RF-Inversion+OTC), and inversion-free methods (FlowEdit variants
on SD3 and FLUX, with and without OTC enhancement).

Figure 7. Semantic editing results across diverse modification categories: RF-Inversion (top row) and RF-Inversion+OTC (bottom row)
across four editing tasks: (a) expression changes, (b) age progression, (c) gender transformation, and (d) object insertion tasks.

Method
RF-Inversion [38]
RF-Inversion+OTC
FlowEdit (SD3) [38]
FlowEdit (SD3)+OTC
FlowEdit (FLUX) [38]
FlowEdit (FLUX)+OTC

L2 ↓
0.0006 ± 0.0001
0.0001 ± 0.0000
0.0001 ± 0.0000
0.0001 ± 0.0000
0.0041 ± 0.0018
0.0001 ± 0.0000

LPIPS ↓
0.135 ± 0.031
0.001 ± 0.000
0.001 ± 0.000
0.001 ± 0.000
0.096 ± 0.032
0.001 ± 0.000

SSIM ↑
0.833 ± 0.022
0.992 ± 0.002
0.990 ± 0.003
0.990 ± 0.003
0.879 ± 0.034
0.993 ± 0.001

Face Rec. ↓
0.387 ± 0.077
0.112 ± 0.062
0.094 ± 0.062
0.093 ± 0.063
0.304 ± 0.136
0.113 ± 0.058

CLIP-I ↑
0.936 ± 0.028
0.999 ± 0.001
0.998 ± 0.001
0.998 ± 0.001
0.868 ± 0.083
0.999 ± 0.001

DINO ↑
0.877 ± 0.035
0.994 ± 0.013
0.995 ± 0.012
0.995 ± 0.012
0.876 ± 0.075
0.996 ± 0.009

PSNR ↑
32.58 ± 1.02
40.71 ± 1.70
40.78 ± 1.04
40.78 ± 1.04
24.26 ± 1.87
40.65 ± 1.09

RT (s) ↓
28.8
28.6
16.5
16.6
28.6
28.7

Table 1. Reconstruction quality comparison on SFHQ dataset using LPIPS, SSIM, face recognition distance, and CLIP-I similarity
metrics under null prompt conditions. Orange highlighting indicates rectified flow-based methods. RT means runtime.

baseline performance while providing additional gains:
FlowEdit
(SD3)+OTC achieves 0.317 vs 0.332 face
recognition distance and 0.969 vs 0.952 CLIP-I similarity.

der transformation, and object insertion. The generalizabil-
ity across diverse tasks validates our unified transport guid-
ance framework for rectified flow editing approaches.

Figure 7 showcases editing versatility across both
paradigms, demonstrating consistent performance improve-
ments across expression modification, age progression, gen-

4.5. Ablation Studies

We conduct systematic ablations on key parameters
controlling our transport-guided framework across both

InputSDEditDDIM InversionNTINTI+P2PRF-InversionRF-Inversion+OTCFlowEdit(SD3)FlowEdit(SD3)+OTCFlowEdit(FLUX)FlowEdit(FLUX)+OTCOriginalSDEditDDIM InversionNTINTI+P2PRF-InversionRF-Inversion+OTCFlowEdit(SD3)FlowEdit(SD3)+OTCFlowEdit(FLUX)FlowEdit(FLUX)+OTC(a)      Original“angry”“laugh”(b)    “A woman”“old”“older”(c)                                        man → woman (d)      Original+ “pepperoni”+ “mushroom”RF-InversionRF-Inversion+OTCLSUN-Bedroom

LSUN-Church

Method

L2 ↓ KID ↓ LPIPS ↓ L2 ↓ KID ↓ LPIPS ↓
86.76
SDEdit-SD1.5 [31, 37]
94.85
SDEdit-Flux [24, 31]
87.90
DDIM Inv. [40]
82.49
NTI [33]
46.45
NTI+P2P [17]
82.55
RF-Inversion [38]
76.10
RF-Inversion+OTC
62.76
FlowEdit (SD3) [22]
61.25
FlowEdit (SD3)+OTC
FlowEdit (FLUX) [22]
61.51
FlowEdit (FLUX)+OTC 57.61

0.788
0.812
0.779
0.720
0.450
0.673
0.553
0.483
0.472
0.464
0.449

0.624
0.698
0.677
0.543
0.523
0.675
0.615
0.535
0.526
0.521
0.496

0.025
0.035
0.117
0.090
0.244
0.027
0.034
0.034
0.032
0.028
0.026

0.089
0.078
0.105
0.099
0.165
0.060
0.057
0.111
0.107
0.066
0.059

90.76
92.45
97.31
87.84
34.50
80.35
69.97
64.44
62.08
60.76
57.43

work enables precise control of editing, with each pa-
rameter addressing distinct aspects of the faithfulness-
editability trade-off. Additional ablations on FlowEdit and
RF-Inversion are presented in the supplementary material.

Table 2. Stroke-to-image reconstruction comparison on LSUN
datasets. Orange highlighting indicates RF based methods.

Method
SDEdit-SD1.5 [31, 37]
SDEdit-Flux [24, 31]
DDIM Inv. [40]
NTI [33]
NTI+P2P [17]
RF-Inversion [38]
OT-Based (Ours)
FlowEdit (SD3) [22]
FlowEdit (SD3)+OTC
FlowEdit (FLUX) [22]
FlowEdit (FLUX)+OTC

Face Rec. ↓ DINO ↑ CLIP-T ↑ CLIP-I ↑

0.631
0.634
0.721
0.769
0.440
0.441
0.395
0.332
0.317
0.336
0.340

0.884
0.889
0.888
0.867
0.955
0.949
0.956
0.961
0.975
0.957
0.972

0.305
0.292
0.312
0.305
0.290
0.298
0.302
0.302
0.301
0.314
0.312

0.714
0.715
0.680
0.670
0.840
0.895
0.910
0.952
0.969
0.923
0.952

Table 3. Semantic editing evaluation on facial modification
tasks. Gray rows: null-text inversion methods; orange rows: rec-
tified flow methods.

editing paradigms.
For inversion-based methods (RF-
Inversion+OTC), we analyze controller guidance η, trans-
port strength β0, and phase parameter ϕ.

Controller Guidance (η). Figure 8 analyzes η ∈ [0, 0.8]
for face aging tasks. This parameter controls the trade-off
between semantic editing toward the target prompt and orig-
inal content preservation. At η = 0, the method prioritizes
semantic transformation, enabling stronger editing but po-
tentially compromising content preservation. Increasing η
applies stronger guidance toward reference image x0, im-
proving structural consistency while reducing modification
magnitude. Optimal performance occurs at η = 0.6.

Phase Parameter (ϕ). The phase parameter ϕ ∈ [0, 1]
governs transport guidance temporal scope through cosine
annealing. Figure 9 shows smaller values (ϕ → 0) concen-
trate transport influence during early denoising steps, em-
phasizing structural preservation, while larger values (ϕ →
1) extend guidance throughout the process, enabling exten-
sive modifications. Smooth interpolation across ϕ values
validates fine-grained control without artifacts.

Transport Strength (β0). Figure 10 illustrates how
β0 ∈ [0, 1] affects transport guidance influence. At β0 =
0,
transport corrections are disabled, allowing semantic
flexibility but potential trajectory deviation.
Increasing
β0 strengthens constraints, improving stability and content
preservation. Optimal performance occurs at β0 = 0.2.

These ablations show that our three-parameter frame-

Figure 8. Controller guidance parameter ablation (η ∈ [0, 0.8])
for age editing using prompt “face of a young man”. Parameter
controls progression from original image (η = 1) toward prompt-
aligned result (η = 0). Top: RF-Inversion; bottom: our approach.

Figure 9. Phase parameter ablation (ϕ ∈ [0, 1]) with fixed β0 =
0.3, η = 0.6, prompt “face of a young man”. Parameter ϕ controls
transition from aged features (ϕ = 0) to youthful appearance (ϕ =
1).

Figure 10. Transport strength parameter ablation (β0 ∈ [0, 1])
with fixed ϕ = 0.1, η = 0.6, prompt “face of a young man”. Pa-
rameter β0 controls trade-off between structural preservation and
semantic flexibility.

5. Conclusion

This work establishes a framework for rectified flow edit-
ing that addresses trajectory optimization challenges by
incorporating transport-theoretic trajectory corrections for
both inversion-based and inversion-free methods, operat-
ing without model retraining or test-time optimization. Ex-
tensive experimental validation demonstrates consistent im-
provements: for inversion-based editing, LPIPS improves
from 0.135 to 0.001 and PSNR from 32.58 to 40.71 dB,
while for inversion-free editing, transport enhancement pro-
vides systematic gains across architectures, particularly for
FLUX (LPIPS: 0.096→0.001, PSNR: 24.26→40.65 dB)
with minimal runtime overhead (<0.1s). While the ap-
proach has limitations—Gaussian approximations may not
trajectory stability emphasis may con-
hold universally,
strain extreme transformations, and optimal parameters
vary between paradigms—the framework establishes opti-
mal transport as a viable theoretical foundation for rectified
flow editing with immediate applicability to existing archi-
tectures and potential for extension to other generative mod-
els facing similar trajectory deviation challenges.

Original0.80.60.40.20RF-InversionOursRF-Inversion+OTCRF-Inversion10.80.60.40.20Original10.80.60.40.20OriginalReferences

[1] Luigi Ambrosio, Nicola Gigli, and Giuseppe Savar´e. Gra-
dient flows: in metric spaces and in the space of probability
measures. Springer, 2005. 4

[2] Mart´ın Arjovsky, Soumith Chintala, and L´eon Bottou.
In Proceed-
Wasserstein generative adversarial networks.
ings of the 34th International Conference on Machine Learn-
ing, ICML 2017, Sydney, NSW, Australia, 6-11 August 2017,
pages 214–223. PMLR, 2017. 2, 3, 4

[3] David Beniaguev. Synthetic faces high quality (sfhq) dataset,

2022. 5

[4] Mikolaj Binkowski, Danica J. Sutherland, Michael Arbel,
and Arthur Gretton. Demystifying MMD gans. In 6th In-
ternational Conference on Learning Representations, ICLR
2018, Vancouver, BC, Canada, April 30 - May 3, 2018, Con-
ference Track Proceedings. OpenReview.net, 2018. 5

[5] Manuel Brack, Felix Friedrich, Katharina Kornmeier,
Linoy Tsaban, Patrick Schramowski, Kristian Kersting, and
Apolin´ario Passos. LEDITS++: limitless image editing us-
ing text-to-image models. In IEEE/CVF Conference on Com-
puter Vision and Pattern Recognition, CVPR 2024, Seattle,
WA, USA, June 16-22, 2024, pages 8861–8870. IEEE, 2024.
2

[6] Yann Brenier. Polar factorization and monotone rearrange-
ment of vector-valued functions. Communications on Pure
and Applied Mathematics, 44:375–417, 1991. 4

[7] Tim Brooks, Aleksander Holynski, and Alexei A. Efros. In-
structpix2pix: Learning to follow image editing instructions.
In IEEE/CVF Conference on Computer Vision and Pattern
Recognition, CVPR 2023, Vancouver, BC, Canada, June 17-
24, 2023, pages 18392–18402. IEEE, 2023. 2

[8] Mingdeng Cao, Xintao Wang, Zhongang Qi, Ying Shan, Xi-
aohu Qie, and Yinqiang Zheng. Masactrl: Tuning-free mu-
tual self-attention control for consistent image synthesis and
In IEEE/CVF International Conference on Com-
editing.
puter Vision, ICCV 2023, Paris, France, October 1-6, 2023,
pages 22503–22513. IEEE, 2023. 2

[9] Mathilde Caron, Hugo Touvron, Ishan Misra, Herv´e J´egou,
Julien Mairal, Piotr Bojanowski, and Armand Joulin. Emerg-
ing properties in self-supervised vision transformers. In 2021
IEEE/CVF International Conference on Computer Vision,
ICCV 2021, Montreal, QC, Canada, October 10-17, 2021,
pages 9630–9640. IEEE, 2021. 5

[10] Marco Cuturi. Sinkhorn distances: Lightspeed computation
of optimal transport. In Advances in Neural Information Pro-
cessing Systems 26: 27th Annual Conference on Neural In-
formation Processing Systems 2013. Proceedings of a meet-
ing held December 5-8, 2013, Lake Tahoe, Nevada, United
States, pages 2292–2300, 2013. 4

[11] Yingying Deng, Xiangyu He, Changwang Mei, Peisong
Wang, and Fan Tang. Fireflow: Fast inversion of rectified
flow for image semantic editing. CoRR, abs/2412.07517,
2024. 3

[12] Patrick Esser, Sumith Kulal, Andreas Blattmann, Rahim
Entezari, Jonas M¨uller, Harry Saini, Yam Levi, Dominik
Lorenz, Axel Sauer, Frederic Boesel, Dustin Podell, Tim

Dockhorn, Zion English, and Robin Rombach. Scaling rec-
tified flow transformers for high-resolution image synthesis.
In Forty-first International Conference on Machine Learn-
ing, ICML 2024, Vienna, Austria, July 21-27, 2024. Open-
Review.net, 2024. 2

[13] Patrick Esser, Sumith Kulal, Andreas Blattmann, Rahim
Entezari, Jonas M¨uller, Harry Saini, Yam Levi, Dominik
Lorenz, Axel Sauer, Frederic Boesel, Dustin Podell, Tim
Dockhorn, Zion English, and Robin Rombach. Scaling rec-
tified flow transformers for high-resolution image synthesis.
In Forty-first International Conference on Machine Learn-
ing, ICML 2024, Vienna, Austria, July 21-27, 2024. Open-
Review.net, 2024. 2, 3

[14] Ishaan Gulrajani, Faruk Ahmed, Mart´ın Arjovsky, Vincent
Improved training of
Dumoulin, and Aaron C. Courville.
wasserstein gans. In Advances in Neural Information Pro-
cessing Systems 30: Annual Conference on Neural Informa-
tion Processing Systems 2017, December 4-9, 2017, Long
Beach, CA, USA, pages 5767–5777, 2017. 2, 3

[15] Johannes Hertrich, Antonin Chambolle, and Julie Delon. On
the relation between rectified flows and optimal transport.
CoRR, abs/2505.19712, 2025. 4

[16] Amir Hertz, Ron Mokady, Jay Tenenbaum, Kfir Aberman,
Yael Pritch, and Daniel Cohen-Or. Prompt-to-prompt image
editing with cross-attention control. In The Eleventh Interna-
tional Conference on Learning Representations, ICLR 2023,
Kigali, Rwanda, May 1-5, 2023. OpenReview.net, 2023. 2

[17] Amir Hertz, Ron Mokady, Jay Tenenbaum, Kfir Aberman,
Yael Pritch, and Daniel Cohen-Or. Prompt-to-prompt image
editing with cross-attention control. In The Eleventh Interna-
tional Conference on Learning Representations, ICLR 2023,
Kigali, Rwanda, May 1-5, 2023. OpenReview.net, 2023. 5, 8
[18] Amir Hertz, Andrey Voynov, Shlomi Fruchter, and Daniel
Cohen-Or. Style aligned image generation via shared atten-
tion. In IEEE/CVF Conference on Computer Vision and Pat-
tern Recognition, CVPR 2024, Seattle, WA, USA, June 16-22,
2024, pages 4775–4785. IEEE, 2024. 2

[19] Jonathan Ho, Ajay Jain, and Pieter Abbeel. Denoising dif-
fusion probabilistic models. In Advances in Neural Informa-
tion Processing Systems 33: Annual Conference on Neural
Information Processing Systems 2020, NeurIPS 2020, De-
cember 6-12, 2020, virtual, 2020. 2

[20] Xuan Ju, Ailing Zeng, Yuxuan Bian, Shaoteng Liu, and
Qiang Xu. Direct inversion: Boosting diffusion-based edit-
ing with 3 lines of code. CoRR, abs/2310.01506, 2023. 2
[21] Alexander Korotin, Daniil Selikhanovych, and Evgeny Bur-
In The Eleventh Interna-
naev. Neural optimal transport.
tional Conference on Learning Representations, ICLR 2023,
Kigali, Rwanda, May 1-5, 2023. OpenReview.net, 2023. 2, 3
Inbar Huberman-
Spiegelglas, and Tomer Michaeli. Flowedit: Inversion-free
text-based editing using pre-trained flow models. CoRR,
abs/2412.08629, 2024. 2, 3, 4, 8
[23] Vladimir Kulikov, Matan Kleiner,

[22] Vladimir Kulikov, Matan Kleiner,

Inbar Huberman-
Spiegelglas, and Tomer Michaeli. Flowedit: Inversion-free
text-based editing using pre-trained flow models. CoRR,
abs/2412.08629, 2024. 3, 5

[24] Rui Lan, Yancheng Bai, Xu Duan, Mingxing Li, Lei Sun,
and Xiangxiang Chu. Flux-text: A simple and advanced dif-
fusion transformer baseline for scene text editing. CoRR,
abs/2505.03329, 2025. 2, 3, 8

[25] Yaron Lipman, Ricky T. Q. Chen, Heli Ben-Hamu, Maxim-
ilian Nickel, and Matthew Le. Flow matching for genera-
tive modeling. In The Eleventh International Conference on
Learning Representations, ICLR 2023, Kigali, Rwanda, May
1-5, 2023. OpenReview.net, 2023. 3, 4

[26] Xingchao Liu, Chengyue Gong, and Qiang Liu.

Flow
straight and fast: Learning to generate and transfer data with
rectified flow. In The Eleventh International Conference on
Learning Representations, ICLR 2023, Kigali, Rwanda, May
1-5, 2023. OpenReview.net, 2023. 2, 3

[27] Xingchao Liu, Xiwen Zhang, Jianzhu Ma, Jian Peng, and
Qiang Liu. Instaflow: One step is enough for high-quality
diffusion-based text-to-image generation. In The Twelfth In-
ternational Conference on Learning Representations, ICLR
2024, Vienna, Austria, May 7-11, 2024. OpenReview.net,
2024. 2, 3

[28] Ilya Loshchilov and Frank Hutter. SGDR: stochastic gradient
descent with warm restarts. In 5th International Conference
on Learning Representations, ICLR 2017, Toulon, France,
April 24-26, 2017, Conference Track Proceedings. OpenRe-
view.net, 2017. 4

[29] S´egol`ene Tiffany Martin, Anne Gagneux, Paul Hagemann,
and Gabriele Steidl. Pnp-flow: Plug-and-play image restora-
In The Thirteenth International
tion with flow matching.
Conference on Learning Representations, ICLR 2025, Sin-
gapore, April 24-28, 2025. OpenReview.net, 2025. 2
[30] Chenlin Meng, Yutong He, Yang Song, Jiaming Song, Jiajun
Wu, Jun-Yan Zhu, and Stefano Ermon. Sdedit: Guided im-
age synthesis and editing with stochastic differential equa-
In The Tenth International Conference on Learn-
tions.
ing Representations, ICLR 2022, Virtual Event, April 25-29,
2022. OpenReview.net, 2022. 2, 5

[31] Chenlin Meng, Yutong He, Yang Song, Jiaming Song, Jiajun
Wu, Jun-Yan Zhu, and Stefano Ermon. Sdedit: Guided im-
age synthesis and editing with stochastic differential equa-
In The Tenth International Conference on Learn-
tions.
ing Representations, ICLR 2022, Virtual Event, April 25-29,
2022. OpenReview.net, 2022. 5, 8

[32] Ron Mokady, Amir Hertz, Kfir Aberman, Yael Pritch, and
Daniel Cohen-Or. Null-text inversion for editing real images
using guided diffusion models. In IEEE/CVF Conference on
Computer Vision and Pattern Recognition, CVPR 2023, Van-
couver, BC, Canada, June 17-24, 2023, pages 6038–6047.
IEEE, 2023. 2

[33] Ron Mokady, Amir Hertz, Kfir Aberman, Yael Pritch, and
Daniel Cohen-Or. Null-text inversion for editing real images
using guided diffusion models. In IEEE/CVF Conference on
Computer Vision and Pattern Recognition, CVPR 2023, Van-
couver, BC, Canada, June 17-24, 2023, pages 6038–6047.
IEEE, 2023. 5, 8

[34] Maitreya Patel, Song Wen, Dimitris N. Metaxas, and Yezhou
Yang. Steering rectified flow models in the vector field for
controlled image generation. CoRR, abs/2412.00100, 2024.
3

[35] Gabriel Peyr´e and Marco Cuturi. Computational optimal
transport: With applications to data science. Foundations
and Trends in Machine Learning, 11(5–6):355–607, 2019.
2, 3

[36] Alec Radford, Jong Wook Kim, Chris Hallacy, Aditya
Ramesh, Gabriel Goh, Sandhini Agarwal, Girish Sastry,
Amanda Askell, Pamela Mishkin, Jack Clark, Gretchen
Krueger, and Ilya Sutskever. Learning transferable visual
models from natural language supervision. In Proceedings
of the 38th International Conference on Machine Learning,
ICML 2021, 18-24 July 2021, Virtual Event, pages 8748–
8763. PMLR, 2021. 5

[37] Robin Rombach, Andreas Blattmann, Dominik Lorenz,
Patrick Esser, and Bj¨orn Ommer. High-resolution image syn-
thesis with latent diffusion models. In IEEE/CVF Conference
on Computer Vision and Pattern Recognition, CVPR 2022,
New Orleans, LA, USA, June 18-24, 2022, pages 10674–
10685. IEEE, 2022. 8

[38] Litu Rout, Yujia Chen, Nataniel Ruiz, Constantine Carama-
nis, Sanjay Shakkottai, and Wen-Sheng Chu. Semantic im-
age inversion and editing using rectified stochastic differen-
tial equations. ICLR, 2025. 3, 4, 5, 7, 8

[39] Nataniel Ruiz, Yuanzhen Li, Varun Jampani, Wei Wei,
Tingbo Hou, Yael Pritch, Neal Wadhwa, Michael Rubinstein,
and Kfir Aberman. Hyperdreambooth: Hypernetworks for
fast personalization of text-to-image models. In IEEE/CVF
Conference on Computer Vision and Pattern Recognition,
CVPR 2024, Seattle, WA, USA, June 16-22, 2024, pages
6527–6536. IEEE, 2024. 5

[40] Jiaming Song, Chenlin Meng, and Stefano Ermon. Denois-
In 9th International Con-
ing diffusion implicit models.
ference on Learning Representations, ICLR 2021, Virtual
Event, Austria, May 3-7, 2021. OpenReview.net, 2021. 5,
8

[41] Jiaming Song, Chenlin Meng, and Stefano Ermon. Denois-
In 9th International Con-
ing diffusion implicit models.
ference on Learning Representations, ICLR 2021, Virtual
Event, Austria, May 3-7, 2021. OpenReview.net, 2021. 2
[42] Yang Song, Jascha Sohl-Dickstein, Diederik P. Kingma, Ab-
hishek Kumar, Stefano Ermon, and Ben Poole. Score-based
generative modeling through stochastic differential equa-
In 9th International Conference on Learning Rep-
tions.
resentations, ICLR 2021, Virtual Event, Austria, May 3-7,
2021. OpenReview.net, 2021. 2

[43] C´edric Villani. Optimal Transport: Old and New. Springer,

2008. 4

[44] C. Villani and American Mathematical Society. Topics in
Optimal Transportation. American Mathematical Society,
2003. 4

[45] Bram Wallace, Akash Gokul, and Nikhil Naik. EDICT:
In
exact diffusion inversion via coupled transformations.
IEEE/CVF Conference on Computer Vision and Pattern
Recognition, CVPR 2023, Vancouver, BC, Canada, June 17-
24, 2023, pages 22532–22541. IEEE, 2023. 2

[46] Jiangshan Wang, Junfu Pu, Zhongang Qi, Jiayi Guo, Yue
Ma, Nisha Huang, Yuxin Chen, Xiu Li, and Ying Shan.
Taming rectified flow for inversion and editing. CoRR,
abs/2411.04746, 2024. 3, 4

[47] Limin Wang, Sheng Guo, Weilin Huang, Yuanjun Xiong,
and Yu Qiao. Knowledge guided disambiguation for large-
scale scene classification with multi-resolution cnns. IEEE
Trans. Image Process., 26(4):2055–2068, 2017. 5

[48] Zhou Wang, Alan C. Bovik, Hamid R. Sheikh, and Eero P.
Simoncelli. Image quality assessment: from error visibility
to structural similarity. IEEE Trans. Image Process., 13(4):
600–612, 2004. 5

[49] Richard Zhang, Phillip Isola, Alexei A. Efros, Eli Shecht-
man, and Oliver Wang. The unreasonable effectiveness of
In 2018 IEEE Con-
deep features as a perceptual metric.
ference on Computer Vision and Pattern Recognition, CVPR
2018, Salt Lake City, UT, USA, June 18-22, 2018, pages 586–
595. Computer Vision Foundation / IEEE Computer Society,
2018. 5

Appendix

A. Mathematical Framework

This appendix presents the mathematical foundations of our
transport-guided rectified flow inversion method and vali-
dates its effectiveness through comprehensive experiments.

A.1. Problem Setup

Consider an image space X and latent space Z of a rec-
tified flow model. The forward process transforms data
x0 ∼ pdata to noise xT ∼ N (0, I) using a velocity field
vθ : Z × [0, T ] → Z. Our method enhances this velocity
field with optimal transport guidance to improve inversion
quality.

A.2. Theoretical Properties

We analyze the theoretical behavior of our transport-guided
approach under standard assumptions for rectified flow
models. Our method solves the transport-guided ODE:

dz
dt

= vθ(zt, t, c) + β0S

(cid:18) T − t
T

(cid:19) ztarget − zt
T − t

(2)

using Euler integration with stepsize ∆t. Let zdiscrete
the output from our Algorithm 1 and zcontinuous
cal continuous solution.

t−∆t

t−∆t denote
the theoreti-

Discretization Error. Under Lipschitz continuity as-

sumptions on vθ, the discretization error satisfies:

∥zdiscrete

t−∆t − zcontinuous

t−∆t

∥2 ≤ L∆t2 + O(∆t3)

(3)

where L depends on ∥vθ∥Lip, transport strength β0, and gra-
dient clipping threshold τ .

Convergence. When ztarget lies within the data distribu-

tion support, the final output satisfies:

E[∥z0 − ztarget∥2

2] ≤ ϵRF + Ctransport · β2

0 · T

(4)

where ϵRF is the base rectified flow reconstruction error and
Ctransport is a constant determined by the latent space diam-
eter and scheduling function S(·).

Edit Control. For ztarget = z0, the edit magnitude is

bounded by:

W 2

2 (zedit, zsource) ≤ β2
0

(cid:90) T

0

S 2

(cid:19)

(cid:18) T − t
T

dt + ϵschedule (5)

where ϵschedule is proportional to ∥∇S∥∞.

These bounds demonstrate that transport guidance intro-
duces controlled modifications that scale predictably with
β0.

B. Implementation Details

implementation of our
We now describe the practical
method. The key challenge is selecting hyperparameters
that balance reconstruction fidelity with editing flexibility.

B.1. Parameter Configuration

Table 4 shows our recommended parameter settings for dif-
ferent tasks. These values were determined through system-
atic optimization on validation sets.

Portrait editing requires lower transport strength to pre-
serve facial identity. Scene editing benefits from higher
phase parameters for smoother transitions. Stroke-to-image
synthesis needs stronger guidance to bridge the domain gap.

C. Experimental Validation

We conducted comprehensive experiments to validate our
method across multiple dimensions: reconstruction quality,
editing flexibility, computational efficiency, and user pref-
erence.

C.1. Experimental Setup

Our evaluation used three datasets: LSUN-Bedroom (300K
images), LSUN-Church (126K images), and SFHQ (10K
images). We compared against seven baselines includ-
ing SDEdit, DDIM Inversion, InstructPix2Pix, and RF-
Inversion. Evaluation metrics included LPIPS (perceptual),
SSIM (structural), PSNR (pixel-level), and FID (distribu-
tional).

C.2. Understanding Parameter Effects

To understand how our method works, we systematically
studied each parameter’s effect on editing quality. This
analysis reveals the intricate relationships between different
components and provides guidance for practical use.

Figure 11 demonstrates how starting time s affects re-
construction quality. Our method shows remarkable sta-
bility across different starting times, maintaining consistent
quality even when initialization occurs at intermediate noise
levels. RF-Inversion, in contrast, suffers significant degra-
dation for s ∈ [0.3, 0.7] with visible texture artifacts and
color shifts. This stability comes from our transport correc-
tion actively guiding trajectories back to the data manifold
regardless of initialization point.

The controller guidance parameter η critically influences
the balance between faithfulness and editability. Figure 12
shows how varying η affects the age transformation. Our
method exhibits smoother interpolation and better preserva-
tion of facial identity across the full parameter range com-
pared to RF-Inversion. This smooth behavior enables fine-
grained control over edit intensity.

The stopping time τ determines when controller guid-
ance ends. Figure 13 reveals that our method maintains
stable performance across a wide range of stopping times.
The optimal range τ ∈ [0.6, 0.8] emerges from balancing
structure preservation with prompt-driven modifications.
Early-stage guidance affects global structure while late-
stage guidance influences fine details.

Table 4. Optimal hyperparameter configurations for different editing tasks. Values represent optimal settings found through grid search,
with exploration ranges in parentheses.

Parameter

Symbol Reconstruction

Semantic Editing

Stroke-to-Image

Controller guidance
Transport strength
Phase parameter
Starting time
Stopping time
Clipping threshold
Integration steps
Guidance scale
Stability parameter

η
β0
ϕ
s
τ
τclip
T
w
δ

1.0
0.1
0.3
0.0
1
1
28
7.5
0.01

1.0
0.1
0.3
0.0
0.25
1
28
7.5
0.01

0.9
0.1
0.3
0.1
0.25
1
28
7.5
0.01

Table 5. Optimal hyperparameter configurations for Transport-Enhanced FlowEdit across FLUX and SD3 architectures. Values represent
optimal settings found through grid search for different editing tasks.

Parameter

Symbol

FLUX

SD3

Recon.

Semantic

Stroke-to-Image Recon.

Semantic

Stroke-to-Image

Source guidance scale
Target guidance scale
Transport strength
Averaging steps
FlowEdit phase
SDEDIT phase
Clipping threshold
Integration steps
Stability parameter

wsrc
wtar
βOT
navg
nmax
nmin
τ
T
δ

1.5
5.5
0.9
1
24
0
1.0
28
0.01

1.5
5.5
0.1
1
24
0
1.0
28
0.01

1.5
5.5
0.3
1
24
21
1.0
28
0.01

3.5
23.5
0.1
1
33
0
1.0
50
0.01

3.5
23.5
0.1
1
33
0
1.0
50
0.01

3.5
23.5
0.3-0.7
1
33
30
1.0
50
0.01

C.3. Parameter Interaction Analysis

Understanding how parameters interact helps optimize per-
formance for specific tasks. Figures 14 and 15 show com-
prehensive parameter sweeps revealing complex relation-
ships.

The phase parameter ϕ modulates how smoothly trans-
port strength decays over time. Lower ϕ values create
sharper transitions suitable for binary edits, while higher
values enable gradual transformations. This interaction
with controller guidance η allows precise control over edit
characteristics.

Transport strength β0 acts as a global scaling factor for
structure preservation. Its interaction with controller guid-
ance η is approximately multiplicative, suggesting indepen-
dent control mechanisms. This insight enables task-specific
optimization strategies.

C.4. Visual Quality Assessment

We evaluated our method’s visual quality across diverse
editing scenarios to demonstrate cross-domain effective-
ness. Figure 16 presents qualitative comparisons using the
FLUX backbone across portrait editing (facial accessories,

expression modification) and interior scene transformation
tasks. Our transport-enhanced approach demonstrates mea-
surably superior edit realism through improved semantic
consistency and enhanced structural preservation compared
to baseline methods. The visual results corroborate our
quantitative findings, particularly evident in fine-grained
detail retention during complex semantic transformations
and reduced artifacts in challenging editing scenarios such
as cross-species modifications and architectural style trans-
fers.

D. Transport Strength Ablation Studies

Tables 6-8 present comprehensive ablation studies examin-
ing transport strength (TS) effects across FlowEdit variants
on different tasks. The optimal transport strength varies
by architecture and task: FlowEdit-FLUX generally ben-
efits from higher transport strengths (TS=1.0 for stroke-to-
image, TS=0.1 for semantic editing), while FlowEdit-SD3
shows more consistent performance across different TS val-
ues, reflecting its already stable baseline performance.

For semantic editing (Table 6), both architectures

Figure 11. Effect of starting time. Prompt: ”A young man”. Comparison between RF-Inversion (top) and our method (bottom). Numbers
below each figure denote starting time scaled by 28 (total denoising steps). Our method maintains stable behavior across different starting
times, avoiding artifacts seen in RF-Inversion at intermediate starting times.

achieve optimal face recognition distances at TS=0.1, with
FlowEdit-FLUX showing more dramatic improvements at
higher transport strengths (Face Rec: 0.364→0.045 at
TS=1.0).
For stroke-to-image tasks (Tables 7 and 8),
FlowEdit-FLUX demonstrates maximum L2 improvements
at TS=1.0, while FlowEdit-SD3 maintains relatively stable
performance across all transport strengths. These results
validate our adaptive transport framework’s ability to ac-
commodate different architectural requirements while pro-
viding systematic improvements across diverse editing sce-
narios.

D.1. Large-Scale Dataset Evaluation

We conducted extensive evaluation on LSUN datasets
to assess performance on complex architectural scenes.
Figure 17 shows comprehensive comparisons on LSUN-
Bedroom dataset. Our method excels in preserving fine de-
tails while enabling semantic modifications. Key strengths
include geometric consistency, texture fidelity, and lighting

coherence throughout edits.

Figure 18 extends this evaluation to LSUN-Church
dataset. The superiority is particularly evident in challeng-
ing cases involving complex geometry and repetitive archi-
tectural patterns. Our transport guidance maintains straight
lines and perspective while preserving intricate details in
stone work and stained glass.

D.2. Advanced Editing Capabilities

Our framework supports sophisticated editing operations
that challenge existing methods. These capabilities demon-
strate the versatility and robustness of our transport-guided
approach.

Gender editing represents one of the most challenging
demographic transformations. Figure 19 shows smooth in-
terpolation between male and female representations. Our
method maintains facial identity throughout the transforma-
tion while gradually adjusting gender-specific features. The
continuous nature of this transformation validates our the-

0246810RF-InversionOursRF-InversionOurs1215202527OriginalFigure 12. Effect of controller guidance parameter η. Prompt: ”A young man”. Comparison between RF-Inversion (top) and our
method (bottom) for η ∈ {0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0}. Increasing η improves faithfulness to original image while
reducing transformation strength. Our method shows smoother interpolation and better identity preservation.

oretical framework’s support for geodesic interpolation in
attribute space.

Age manipulation presents similar challenges with addi-
tional complexity from aging patterns. Figure 20 demon-
strates bidirectional age editing capabilities. Our method
successfully ages and de-ages subjects while preserving es-
sential facial characteristics. The smooth progression from
”young” to ”older” shows natural aging transitions without
artifacts.

Sequential editing tests the method’s ability to maintain
coherence through multiple modifications. Figure 21 show-
cases progressive addition of pizza toppings followed by
style transfer. Each modification preserves previous edits
while seamlessly integrating new elements. This compo-
sitional property emerges from our transport formulation
maintaining consistent reference to the original image.

Multi-modal transformations combine style transfer with
expression control. Figure 22 demonstrates simultaneous
Disney cartoon stylization and facial expression generation.

This challenging scenario requires balancing competing ob-
jectives: maintaining cartoon aesthetics while accurately
rendering expressions. Our transport guidance naturally
handles this multi-objective optimization through its prin-
cipled geometric framework.

D.3. Diverse Application Scenarios

To demonstrate broad applicability, we tested our method
across various editing paradigms. Figure 23 validates per-
formance on non-rigid transformations like pose changes,
image restoration tasks, and selective color modifications.
Each scenario demonstrates our method’s ability to adapt
its guidance strategy to specific edit requirements.

D.4. Extension to Text-to-Image Generation

We extended our framework to pure generation tasks by in-
terpreting generation as editing from pure noise. Figure 24
shows our FluxOT-SDE method compared to Flux and
FluxSDE baselines. The transport guidance improves sam-

Original1.00.90.80.70.60.50.40.30.20.10RF-InversionOursRF-InversionOursFigure 13. Effect of controller guidance stopping time. Prompt: ”A young man”. Comparison between RF-Inversion (top) and our
method (bottom) for fixed starting time s = 0 and varying stopping time τ . Numbers below figures denote stopping time scaled by 28.
Our method demonstrates stable behavior across different stopping times.

ple quality through enhanced detail coherence, improved
prompt adherence, and reduced artifacts in challenging do-
mains.

Discretization robustness is crucial for practical deploy-
ment. Figure 25 analyzes performance across different step
counts. Our method maintains quality even at 50 steps
where baseline methods show significant degradation. This
robustness stems from transport correction compensating
for discretization errors.

D.5. Robustness Analysis

Practical applications require methods robust to stochas-
tic variations. Figure 26 evaluates sensitivity to different
initializations from p(x1|x0) across portrait, architectural,
and interior design images. Our method produces consis-
tent results with minimal variance across different random
seeds. This stability is crucial for reproducible outputs and
emerges from transport guidance acting as a regularizer.

E. Conclusion

This appendix provides comprehensive documentation of
our unified optimal transport framework for rectified flow
editing. Through rigorous mathematical analysis and ex-
tensive empirical validation across both inversion-based
and inversion-free paradigms, we demonstrate that opti-
mal transport theory provides a principled foundation for
enhancing image editing quality across diverse architec-
tures and tasks. Our framework achieves consistent im-
provements—ranging from 7.8% to 99.3% across differ-
ent metrics—while maintaining computational efficiency
with minimal runtime overhead (¡0.1s). The transport
strength ablation studies reveal architecture-specific opti-
mal configurations, with FlowEdit-FLUX benefiting from
higher transport guidance and FlowEdit-SD3 showing ro-
bust performance across transport strength ranges. The
synergy between theoretical foundations and practical ef-
fectiveness across both editing paradigms establishes this
unified framework as a significant advance in rectified flow

0246810RF-InversionOursRF-InversionOurs1215202527OriginalFigure 14. Parameter interaction: η vs. ϕ. Results for prompt ”face of a young man” with β0 = 0.1 fixed. Rows show
η ∈ {0, 0.2, 0.4, 0.6, 0.8, 1.0} and columns show ϕ ∈ {0, 0.2, 0.4, 0.6, 0.8, 1.0}. The progression shows how η controls transforma-
tion strength while ϕ modulates interpolation behavior.

editing, providing immediate applicability to existing sys-
tems and a foundation for future transport-based generative
modeling research.

10.80.60.40.2010.80.60.40.20Figure 15. Parameter interaction: η vs. β0. Results for prompt ”face of a young man” with ϕ = 0.3 fixed. Rows show
η ∈ {0, 0.2, 0.4, 0.6, 0.8, 1.0} and columns show β0 ∈ {0, 0.2, 0.4, 0.6, 0.8, 1.0}. The progression demonstrates how η controls transfor-
mation intensity while β0 modulates feature preservation.

10.80.60.40.2010.80.60.40.20Figure 16. Comparison using Flux backbone. Qualitative comparison of editing methods using Flux diffusion model. Results for portrait
editing (top) and interior scene editing (bottom), comparing SDEdit (Flux), Flux Inversion, RF-Inversion, and our method. Our approach
demonstrates competitive performance in preserving image quality and achieving desired edits.

Figure 17. Qualitative comparison on LSUN-Bedroom dataset. Comparison with state-of-the-art methods including SDEdit, DDIM
Inversion, NTI, NTI+P2P, LEDITSS++, InstructPix2Pix, and RF-Inversion. Our method demonstrates competitive performance in pre-
serving image quality and maintaining realistic bedroom scene coherence across diverse layouts and lighting conditions.

Figure 18. Qualitative comparison on LSUN-Church dataset. Comparison with state-of-the-art methods including SDEdit, DDIM In-
version, NTI, NTI+P2P, LEDITS++, InstructPix2Pix, and RF-Inversion. Our method demonstrates competitive performance in preserving
architectural details and maintaining realistic church scene coherence across diverse building styles and contexts.

OriginalSDEdit (Flux)RF-InversionFlux InversionRF-Inversion + OT couplingFlowEdit(SD3.5)FlowEdit(SD3.5)+OTFlowEdit(FLUX)FlowEdit(FLUX)+OTInputSDEditDDIM InversionNTINTI+P2PRF-InversionInstructPix2PixLEDITS++RF-Inversion+OTCFlowEdit(SD3.5)FlowEdit(SD3.5)+OTCFlowEdit(FLUX)FlowEdit(FLUX)+OTCInputSDEditDDIM InversionNTINTI+P2PRF-InversionInstructPix2PixLEDITS++RF-Inversion+OTCFlowEdit(SD3.5)FlowEdit(SD3.5)+OTCFlowEdit(FLUX)FlowEdit(FLUX)+OTCFigure 19. Gender editing. Smooth interpolation between male and female representations. Comparison between RF-Inversion (top) and
our method (bottom) demonstrates progressive gender transformation while maintaining facial identity and image quality. The gradual
transition shows controlled gender editing with consistent interpolation steps.

Figure 20. Age editing. Controlled age transformations in both directions. Comparison between RF-Inversion (top) and our method
(bottom) shows progressive age changes: aging a woman from ”A woman” → ”old” → ”older” (left) and age reduction from ”A man” →
”young” → ”younger” (right). Our approach maintains facial identity throughout the transformation process.

RF-InversionOursRF-InversionOurs“A woman”“old”“older”RF-InversionOurs“A man”“young”“younger”Figure 21. Sequential object insertion and style transfer. Text-guided sequential insertion starting from original pizza image, progres-
sively adding ”pepperoni”, ”mushroom”, ”green leaves”, and finally ”in lego style”. Comparison between RF-Inversion (top) and our
method (bottom) demonstrates coherence maintenance throughout sequential editing while preserving previously added elements.

RF-InversionOursOriginal+ “pepperoni”+ “mushroom”+ “green leaves”+ “in legostyle”Figure 22. Stylization with facial expression editing. Transformation to Disney 3D cartoon style while generating various facial ex-
pressions for girl (top) and boy (bottom) portraits. Comparison with RF-Inversion shows consistent stylization quality across diverse
expressions including surprised, scared, frowning, yawning, laughing, grinning, sad, smiling, winking, gasping, and angry expressions.

RF-InversionOursOriginal“surprised”“scared”“frowning”“yawning”“laughing”RF-InversionOurs“grinning”“angry”“sad”“smiling”“winking”“gasping”“Face of a girl in disney3d cartoon style”“Face of a boy in disney3d cartoon style”RF-InversionOursOriginal“laugh”“smirking”“frown”“angry”“yelling”Figure 23. Image editing across diverse tasks. Comparison with RF-Inversion on (a) non-rigid transformations (”jumping dog” and ”cat
yawning”), (b) image restoration tasks (”a rabbit” and ”a turtle”), and (c) local color changes (”blue car, yellow flowers” and ”a red car”).
Our approach demonstrates effective handling of complex semantic edits while preserving image quality and context.

“jumping dog” with OursInput“jumping dog” with RF-Inversion“cat yawning” with OursInput“cat yawning” with RF-InversionNon-rigid(a)“a rabbit” with OursInput“a rabbit” with RF-Inversion“a turtle” with OursInput“a turtle” with RF-InversionRestoration(b)“blue car, yellow flowers”with OursInput“blue car, yellow flowers”with RF-Inversion“a red car” with OursInput“a red car” with RF-InversionColorchange(c)Figure 24. Text-to-image generation using rectified flow SDE. Comparison of FluxOT-SDE with Flux and FluxSDE baselines across
diverse prompts including fantasy creatures, sci-fi scenes, and realistic portraits. Our approach shows competitive performance while
maintaining visual coherence, fine detail preservation, and faithful adherence to text descriptions.

Prompt:“portrait,lookingtoonesideofframe,luciddream-like3dmodelofanowl,videogamecharacter,forest,wonderland,photorealism,cinematicartisticstyle.”FluxFluxSDEFluxOT-SDE(Ours)FluxFluxSDEFluxOT-SDE(Ours)Prompt:“arobotwithareflectivehelmet,ironarmor,photorealistic,inshadesofredandgoldenbrown,darkgloomyenvironment,epicscene.”Prompt:“aspaceelevator,cinematicscifiart,spacecraftsflyinginthebackground”Prompt:“a3dmodelofamagicalcreature,longnose,greencolor,movieasset,ultradetailed.”Prompt:“adragonsoaringthroughthesky,battleground,peoplefightingontheground.”Prompt:“ageniusscientist,inhis60sstands,writingontheblackboard,whitehair,whitebeard,roundspectacles.”Figure 25. T2I generation across discretization steps. Comparison of FluxODE (top), FluxSDE (middle), and FluxOT-SDE (bottom) for
different step counts (50, 100, 300, 500, 700, 1000) on prompts ”vibrant kaleidoscopic bird in lush rainforest” and ”futuristic robot made
of fractals”. Our FluxOT-SDE maintains quality even at lower step counts while preserving stochastic sampling benefits.

FluxODEFluxSDEFluxOT-SDEPrompt: “This dreamlike digital art captures a vibrant, kaleidoscopic bird in a lush rainforest”.501003005007001000Prompt: “A futuristic robot depicted entirely out of fractals”.501003005007001000FluxODEFluxSDEFluxOT-SDEFigure 26. Robustness to initialization. Given input image x0 and 5 different samples {xi
i=1 from p(x1|x0), we evaluate robustness
across portrait (top), architectural (middle), and interior (bottom) images. Our method demonstrates consistent generation quality and
semantic coherence across all starting points, while RF-Inversion shows sensitivity to initialization.

1}5

RF-InversionOursInput𝑥!!𝑥!"𝑥!#𝑥!$𝑥!%RF-InversionOursRF-InversionOursRF-InversionOursMethod
FlowEdit-SD3
FlowEdit-Flux
FlowEdit-SD3
FlowEdit-Flux
FlowEdit-SD3
FlowEdit-Flux
FlowEdit-SD3
FlowEdit-Flux
FlowEdit-SD3
FlowEdit-Flux
FlowEdit-SD3
FlowEdit-Flux
FlowEdit-SD3
FlowEdit-Flux
FlowEdit-SD3
FlowEdit-Flux
FlowEdit-SD3
FlowEdit-Flux
FlowEdit-SD3
FlowEdit-Flux
FlowEdit-SD3
FlowEdit-Flux
FlowEdit-SD3
FlowEdit-Flux

Face Rec DINO CLIP-T CLIP-I Transport Strength (TS)

0.332
0.336
0.044
0.045
0.083
0.050
0.137
0.067
0.172
0.097
0.198
0.136
0.220
0.172
0.245
0.214
0.267
0.260
0.289
0.304
0.317
0.340
0.338
0.364

0.961
0.957
0.998
0.998
0.998
0.998
0.995
0.998
0.993
0.997
0.991
0.994
0.988
0.990
0.986
0.985
0.983
0.981
0.981
0.976
0.975
0.972
0.976
0.968

0.302
0.314
0.245
0.245
0.248
0.244
0.256
0.243
0.276
0.244
0.290
0.254
0.297
0.279
0.299
0.296
0.299
0.302
0.300
0.304
0.301
0.312
0.302
0.311

0.9523
0.9233
0.9798
0.9799
0.9796
0.9798
0.9786
0.9796
0.9769
0.9791
0.9750
0.9778
0.9732
0.9756
0.9713
0.9729
0.9696
0.9703
0.9679
0.9673
0.9690
0.9520
0.9643
0.9620

without OTC
without OTC
1.0
1.0
0.9
0.9
0.8
0.8
0.7
0.7
0.6
0.6
0.5
0.5
0.4
0.4
0.3
0.3
0.2
0.2
0.1
0.1
0.0
0.0

Table 6. Comparison of FlowEdit-SD3 and FlowEdit-Flux across
different transport strengths (TS). Best values per column are high-
lighted in bold. Green lines correspond to those in Table 3 (Seman-
tic editing evaluation on facial modification tasks).

Method
FlowEdit-SD3
FlowEdit-Flux
FlowEdit-SD3
FlowEdit-Flux
FlowEdit-SD3
FlowEdit-Flux
FlowEdit-SD3
FlowEdit-Flux
FlowEdit-SD3
FlowEdit-Flux
FlowEdit-SD3
FlowEdit-Flux
FlowEdit-SD3
FlowEdit-Flux
FlowEdit-SD3
FlowEdit-Flux
FlowEdit-SD3
FlowEdit-Flux
FlowEdit-SD3
FlowEdit-Flux
FlowEdit-SD3
FlowEdit-Flux
FlowEdit-SD3
FlowEdit-Flux

L2
62.7600
61.5098
60.7789
52.1814
60.5673
52.6430
60.4712
53.3547
60.2788
53.5662
60.5096
54.2779
60.9136
55.1626
61.2505
56.5282
61.6637
57.6053
61.9714
59.0094
62.2407
60.3173
78.0894
61.5098

LPIPS
0.5354
0.5213
0.5159
0.4565
0.5167
0.4636
0.5188
0.4650
0.5194
0.4687
0.5219
0.4727
0.5246
0.4787
0.5259
0.4889
0.5296
0.4962
0.5329
0.5053
0.5322
0.5124
0.5875
0.5213

KID
0.03395
0.02832
0.03046
0.03890
0.03230
0.03851
0.03599
0.03676
0.03279
0.03735
0.03385
0.03395
0.03298
0.02891
0.03153
0.03007
0.03347
0.02629
0.03492
0.02939
0.03492
0.02968
0.03967
0.02832

Transport Strength (TS)
without OT
without OT
1.0
1.0
0.9
0.9
0.8
0.8
0.7
0.7
0.6
0.6
0.5
0.5
0.4
0.4
0.3
0.3
0.2
0.2
0.1
0.1
0.0
0.0

Table 7. Comparison of FlowEdit results (SD3 and Flux) across
different transport strengths (TS). Best values per column are high-
lighted in bold. Green lines correspond to those in Table 2 (Stroke-
to-image reconstruction comparison on LSUN-Bedroom dataset).

Method
FlowEdit-SD3
FlowEdit-Flux
FlowEdit-SD3
FlowEdit-Flux
FlowEdit-SD3
FlowEdit-Flux
FlowEdit-SD3
FlowEdit-Flux
FlowEdit-SD3
FlowEdit-Flux
FlowEdit-SD3
FlowEdit-Flux
FlowEdit-SD3
FlowEdit-Flux
FlowEdit-SD3
FlowEdit-Flux
FlowEdit-SD3
FlowEdit-Flux
FlowEdit-SD3
FlowEdit-Flux
FlowEdit-SD3
FlowEdit-Flux
FlowEdit-SD3
FlowEdit-Flux

L2
64.4350
60.7643
61.8576
53.4074
61.7287
53.6652
62.0785
53.6836
62.0810
53.9965
62.7045
54.7329
62.8149
55.5246
62.9438
56.3530
63.6434
57.4308
63.6618
58.8384
64.0300
59.8877
78.3346
61.3053

LPIPS
0.4833
0.4647
0.4703
0.4244
0.4707
0.4271
0.4720
0.4283
0.4723
0.4287
0.4752
0.4310
0.4770
0.4355
0.4788
0.4409
0.4800
0.4496
0.4783
0.4536
0.4823
0.4598
0.5270
0.4647

KID
0.11119
0.06521
0.10823
0.05987
0.11303
0.06425
0.10481
0.06699
0.10706
0.06138
0.10864
0.06302
0.11015
0.06097
0.11494
0.06110
0.11960
0.05895
0.11577
0.05932
0.11727
0.06603
0.13755
0.06521

Transport Strength (TS)
without OT
without OT
1.0
1.0
0.9
0.9
0.8
0.8
0.7
0.7
0.6
0.6
0.5
0.5
0.4
0.4
0.3
0.3
0.2
0.2
0.1
0.1
0.0
0.0

Table 8. Comparison of FlowEdit results (SD3 and Flux) across
different transport strengths (TS). Best values per column are high-
lighted in bold. Green lines correspond to those in Table 2 (Stroke-
to-image reconstruction comparison on LSUN-Church dataset).

