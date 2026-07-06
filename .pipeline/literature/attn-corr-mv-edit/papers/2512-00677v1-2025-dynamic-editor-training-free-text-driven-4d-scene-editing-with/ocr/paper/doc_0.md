Dynamic-eDiTor: Training-Free Text-Driven 4D Scene Editing
with Multimodal Diffusion Transformer

Dong In Lee1,2* ‡ Hyungjun Doh1* Seunggeun Chi1 Runlin Duan1

Sangpil Kim2† Karthik Ramani1†

1Purdue University

2Korea University

5
2
0
2

v
o
N
0
3

]

V
C
.
s
c
[

1
v
7
7
6
0
0
.
2
1
5
2
:
v
i
X
r
a

Figure 1. We propose Dynamic-eDiTor enables flexible and high-quality editing of pre-trained 4D Gaussian Splatting [55] models lever-
aging Multimodal Diffusion Transformer [11, 54] guided solely by text instructions. Through its design focused on both multi-view and
temporal consistency, our approach demonstrates robust performance, producing realistic and fine-grained 4D scene manipulation.

Abstract

Recent progress in 4D representations, such as Dy-
namic NeRF and 4D Gaussian Splatting (4DGS), has en-
abled dynamic 4D scene reconstruction. However, text-
driven 4D scene editing remains under-explored due to the
challenge of ensuring both multi-view and temporal con-
sistency across space and time during editing. Existing
studies rely on 2D diffusion models that edit frames inde-
pendently, often causing motion distortion, geometric drift,
and incomplete editing. We introduce Dynamic-eDiTor, a
training-free text-driven 4D editing framework leveraging
Multimodal Diffusion Transformer (MM-DiT) and 4DGS.
This mechanism consists of Spatio-Temporal Sub-Grid At-
tention (STGA) for locally consistent cross-view and tem-
poral fusion, and Context Token Propagation (CTP) for
global propagation via token inheritance and optical-flow-
guided token replacement. Together, these components al-
low Dynamic-eDiTor to perform seamless, globally con-

*Co-first authors.
†Co-corresponding authors.
‡Work done at Purdue University as a visiting scholar.

sistent multi-view video without additional training and
directly optimize pre-trained source 4DGS. Extensive ex-
periments on multi-view video dataset DyNeRF demon-
strate that our method achieves superior editing fidelity
and both multi-view and temporal consistency prior ap-
proaches. Project page for results and code:: https:
//di-lee.github.io/dynamic-eDiTor/

1. Introduction

Recent advances in 3D representations, such as Neural
Radiance Field (NeRF) [36] and 3D Gaussian Splatting
(3DGS) [23], have achieved significant progress in photo-
realistic 3D reconstruction of real-world scenes. More re-
cently, 4D representations such as Dynamic NeRF [41] and
4D Gaussian Splatting (4DGS) [55] extend 3D representa-
tions into the time domain, enabling spatio-temporally co-
herent reconstruction. However, text-driven 4D scene edit-
ing remains under-explored, primarily due to the difficulty
of maintaining both multi-view and temporal consistency
across space and time during editing.

In this work, we focus on the multi-view video setting of
4DGS, which provides richer viewpoint coverage but fur-

1

“Change the entire scene into a pencil sketch drawing”“Make the salmon glow with a magical blue light”Novel 4D Renderings from Pre-trained 4DGS“Change his clothes into a red shirt”Novel 4D Renderings from Edited 4DGSSource 4D Scene “Sear Steak”Source 4D Scene “Flame Salmon”Source 4D Scene “Cook Spinach” 
 
 
 
 
 
ther amplifies the difficulty of achieving both multi-view
and temporal consistency during editing. While 3D editing
primarily focuses on multi-view consistency, 4D editing in-
troduces the further challenge of ensuring both multi-view
and temporal consistency across viewpoints and time.

Recent studies [18, 27, 37] have attempted 4D scene edit-
ing by combining 2D diffusion models with 4D representa-
tions [46, 55]. However, these methods typically perform
frame-wise editing or require per-scene finetuning of the 2D
diffusion model [4], lacking a unified mechanism to jointly
process information across views and time. Consequently,
they struggle with non-rigid content manipulation and are
often limited to style-oriented edits, leading to motion dis-
tortions, geometric drift, and incomplete editing results.

To address these limitations, we propose Dynamic-
eDiTor, a novel training-free, text-driven 4D editing frame-
work that
leverages Multimodal Diffusion Transformer
(MM-DiT) [11, 54] and 4DGS. Our goal is to maintain
globally coherent motion and geometry while enabling flex-
ible, semantically grounded edits. To this end, we propose
Grid-based Spatio-Temporal Propagation, which represents
the entire multi-view video as a unified camera-time grid
and jointly aggregates spatial and temporal information and
propagates the fused features across throughout the grid.

As its foundation, we introduce Spatio-Temporal Sub-
Grid Attention (STGA), which extends MM-DiT’s dual-
stream self-attention to operate on localized spatio-temporal
sub-grids. By jointly attending to adjacent viewpoints and
neighboring time steps, STGA enables coherent local fea-
ture fusion without additional training. We additionally
identify a vital layer range in MM-DiT where incorporat-
ing STGA yields the strongest improvements in multi-view
and temporal consistency.

To ensure that the fused information is globally prop-
agated throughout the multi-view video, we further intro-
duce Context Token Propagation (CTP), an explicit propa-
gation mechanism that transfers fused tokens along a struc-
tured traversal path over the entire multi-view video. To-
kens in overlapping regions are fully inherited, while non-
overlapping temporal regions are updated through flow-
guided token warping using optical flow [47]. This unified
propagation strategy ensures coherent feature flow across
views and time, reinforcing multi-view and temporal con-
sistency and enabling stable, high-fidelity 4D optimization.
Finally, the edited frames are directly used to optimize
the pre-trained 4DGS without the Iterative Dataset Update
(IDU) [18, 37], resulting in globally consistent 4D content
that faithfully reflects the desired edits.

We validate Dynamic-eDiTor on the multi-view video
dataset DyNeRF [33], achieving superior editing fidelity,
temporal smoothness, and robustness compared to state-of-
the-art methods. Our key contributions are as follows:

• We present Dynamic-eDiTor, a novel training-free, text-

driven 4D editing framework that leverages MM-DiT [11,
54] and 4DGS [55] to enable spatially and temporally
consistent dynamic 4D scene editing.

• We

propose Spatio-Temporal Sub-Grid Attention
(STGA), which jointly attends across adjacent view-
points and neighboring time steps to integrate spatial and
temporal features on a vital layer range in MM-DiT.

• We introduce Context Token Propagation (CTP), an
explicit propagation mechanism that distributes fused
spatio-temporal information across the entire multi-view
video by inheriting tokens in overlapping regions and re-
placing non-overlapping regions via flow-based warping.
• Through extensive qualitative and quantitative exper-
iments, we demonstrate that Dynamic-eDiTor signifi-
cantly outperforms existing methods in 4D editing fi-
delity, spatio-temporal stability, and robustness.

2. Related Work

2.1. 2D Editing

2D diffusion models have demonstrated remarkable gener-
alization and controllability for text-guided image editing.
U-Net-based [43] models such as Prompt-to-Prompt [19],
SDEdit [35], and InstructPix2Pix [4] enable text-guided im-
age manipulation via controlled denoising. More recently,
Diffusion Transformers (DiT) [39] replace the U-Net back-
bone with a Transformer architecture [10, 48], offering im-
proved scalability and visual coherence. This approach has
evolved into multimodal variants such as Multimodal Dif-
fusion Transformer (MM-DiT) [11]. MM-DiT employs a
dual-stream architecture, processing text and image tokens
in parallel streams fused via joint attention. Building on
this trend, MM-DiT-based editors such as FLUX [28, 29],
HiDream [5], and Qwen-Image-Edit [54] achieve precise
instruction-driven image editing. Leveraging the MM-DiT,
our Dynamic-eDiTor extends a MM-DiT-based image ed-
itor to maintain consistency across time and viewpoints
within a unified 4D framework.

2.2. 3D Scene Editing

Neural Radiance Fields (NeRF) [36] and 3D Gaussian
Splatting (3DGS) [23] have enabled high-fidelity 3D re-
construction and inspired extensive research on 3D scene
editing. Instruct-NeRF2NeRF [17] introduces the Iterative
Dataset Update (IDU) that edits the rendered image using
a 2D diffusion model [4] while optimizing the underly-
ing 3D model, NeRF. GaussianEditor [50] adopts IDU on
3DGS and explicitly controls 3D Gaussians. Recently, Ed-
itSplat [31] achieves high-fidelity 3D edits by integrating
multi-view information into the diffusion process and ex-
plicitly pruning 3DGS. Despite these advances, existing 3D
editing methods [6, 9, 22, 51, 56, 61, 62] primarily focus on
enforcing multi-view consistency within static scenes, and
cannot handle temporal dynamics across frames.

2

Figure 2. Dynamic-eDiTor Overview. We represent the multi-view video as a unified camera–time grid. Dynamic-eDiTor combines
Spatio-Temporal Sub-Grid Attention (STGA), which performs locally coherent cross-view and temporal fusion within each sub-grid, with
Context Token Propagation (CTP), which globally propagates the aggregated features across the grid via Full Token Inheritance and
Flow-guided Token Replacement for robust spatio-temporal consistency enforcement. Together, these modules enable seamless, globally
consistent multi-view video editing without additional training, while directly optimizing the pre-trained 4DGS.

2.3. 4D Scene Editing

Extending 3D scene editing to 4D representations intro-
duces the additional challenge of maintaining temporal con-
Instruct
sistency while preserving multi-view coherence.
4D-to-4D [37] first applied diffusion-based 2D editing to
sequentially rendered frames while optimizing the under-
lying NeRF-based 4D model, while 4D-Editor [21] incor-
porates spatial segmentation and motion-aware propagation
for object-level editing. Control4D [45] enables 4D por-
trait editing by distilling the knowledge from a 2D diffusion
into a 4D GAN [16] generator. CTRL-D [18] finetunes In-
structPix2Pix [4] with prior-preservation loss [44] per scene
for consistent 2D edits and iteratively optimizes 4DGS. In-
struct4DGS [27] edits canonical Gaussians first and em-
ploys score-distillation-based [40] refinement for tempo-
ral smoothness. While these methods demonstrate notable
progress, they still edit frames independently without simul-
taneously processing information across views and time, of-
ten causing motion or geometric distortion. In contrast, our
Dynamic-eDiTor achieves consistent 4D editing by jointly
editing cross-view and temporal frames, and by propagating
these context tokens to the entire multi-view video.

3. Preliminary

3.1. 4D Scene Representation

3D Gaussian Splatting (3DGS) [23] represents a scene
as a set of anisotropic Gaussian primitives G =
{(µi, Σi, ci, αi)}N
i=1, each defined by its position, covari-
ance, color, and opacity. Rendering is performed via dif-
ferentiable alpha compositing. To model dynamic scenes,

4D Gaussian Splatting (4DGS) [55] extends this represen-
tation with a deformation field that maps canonical Gaus-
sians to their deformed states over time. The field predicts
offsets for position, rotation, and scale using MLPs ϕx, ϕr,
and ϕs: ∆x = ϕx(z), ∆r = ϕr(z), and ∆s = ϕs(z),
where z is a temporal feature encoding the dynamic state
of the scene. The final deformed Gaussian parameters are
obtained as:

(x′, r′, s′) = (x + ∆x, r + ∆r, s + ∆s),

(1)

yielding the time-varying Gaussian set G′.

4. Method

We propose a novel training-free 4D editing framework,
Dynamic-eDiTor, carefully designed to achieve spatially
and temporally consistent 4D scene editing leveraging Mul-
timodal Diffusion Transformer (MM-DiT) [11, 54].
Ini-
tially, our approach edits source multi-view video frames
at 1 FPS corresponding to a pre-trained 4D Gaussian Splat-
ting (4DGS) [55], ensuring both multi-view and temporal
consistency. The edited frames are then used to directly op-
timize the underlying pre-trained 4DGS representation.

4.1. Grid-based Spatio-Temporal Propagation

To ensure both multi-view and temporal consistency in
multi-view video editing, we introduce Grid-based Spatio-
Temporal Propagation, which enables coherent feature flow
across the entire scene through two components: (1) Spatio-
Temporal Sub-Grid Attention (STGA) for local fusion
across adjacent views and neighboring time steps and (2)
Context Token Propagation (CTP) for globally propagating

3

Change his clothes toSpiderman costumeSpatio-Temporal Sub-Grid Attention (STGA)Double-Stream Self-AttentionContext Token Propagation (CTP)t = n-1t = nt = nt = n+1Full Token Inheritancet = n-1t = nt = n+1cam vcam v+1camvcamv+1Flow-based Token ReplacementGrid-based	Spatio-Temporal	PropagationGrid from Multi-View Video(1FPS)t = 0cam 0t = 1t = 2t = 3t = Tcam 1cam 2cam VMM-DiT block #0 w/ STGAMM-DiT block #29 w/ STGA MM-DiT block #30………MM-DiT block #n  w/ STGAVital Layer Range4D Gaussian SplattingEdited Frames……………DirectOptimization………………Text InstructionSpatio-Temporal Sub-GridText InstructionMM-DiT block #59the fused information through the entire multi-view video.
We begin by representing all multi-view video frames as

a unified camera–time grid:

Grid = {fv,t | v ∈ [0, . . . , V ], t ∈ [0, . . . , T ]},

(2)

where fv,t is the frame captured by viewpoint v at time
index t. The Grid’s rows correspond to different viewpoints
and columns represent temporally aligned frames.

To enable localized spatio-temporal fusion, we partition
the Grid into overlapping 2 × 2 sub-grid Sv,t at position
(v, t) on Grid defined as:

Sv,t = {fv,t, fv+1,t, fv,t+1, fv+1,t+1},

(3)

each covering adjacent views and neighboring time steps.
These sub-grids serve as the atomic processing units for
STGA, allowing each local region to aggregate and share
information across both the view and temporal axes.

To propagate information across the entire V × T Grid,
we process the sub-grids sequentially using an asymmetric
sliding pattern. We first sweep vertically along the spatial
axis at t=0 to establish multi-view alignment, and then slide
horizontally along the temporal axis to propagate consis-
tency over time. The induced overlaps between neighboring
sub-grids provide the structural linkage for STGA and CTP
to effectively distribute information, enforcing globally co-
herent spatio-temporal editing.

4.1.1. Spatio-Temporal Sub-Grid Attention (STGA)

Grid-based Spatio-Temporal Propagation’s foundation is
the fusion of information within local neighborhoods.
We propose Spatio-Temporal Sub-Grid Attention (STGA),
which extends the dual-stream self-attention mechanism in
MM-DiT architecture [11] to jointly attend adjacent views
and temporally neighboring frames.

Instead of processing each frame’s feature independently
as in standard MM-DiT, STGA operates on a local sub-
grid Sv,t, enabling each frame to aggregate features from
its cross-view and temporal neighbors. Each sub-grid con-
tains four frames, and every frame fi ∈ Sv,t is sequentially
processed as a query in turn. Following MM-DiT’s dual-
stream attention design, the attention calculation involves
two parts–the text stream and image-feature stream. For
given frame fi, we use its image query Qfi. We then ex-
tend the image-feature stream by concatenating all frame-
level features within the sub-grid Sv,t to construct joint key
and value sets KSv,t and VSv,t:

KSv,t = [Kfv,t , Kfv+1,t, Kfv,t+1, Kfv+1,t+1],
VSv,t = [Vfv,t , Vfv+1,t, Vfv,t+1, Vfv+1,t+1].

(4)

The STGA for each frame fi integrates the text stream
Qtxt, Ktxt, Vtxt with our modified, spatio-temporal image
stream. We then apply Rotary Position Embeddings (RoPE)
to the image queries Qfi, KSv,t , VSv,t to provide positional

Figure 3. Vital Layer Range Analysis. We analyze the im-
pact of applying Spatio-Temporal Sub-Grid Attention (STGA)
across different layer ranges in MM-DiT [11, 54] during the multi-
view video editing process. Performance is evaluated by tem-
poral consistency (Warping Error [30]), multi-view consistency
(MEt3R [2]), and editing fidelity (CLIP Text-Image Directional
Similarity [42]). Applying STGA to the early ∼30 layers pro-
vides the best trade-off between consistency and editing fidelity.

information before the softmax operation:

STGA(Sv,t) = softmax

(cid:16)

[Ktxt, RoPE(KSv,t )]⊤/

[Qtxt, RoPE(Qfv,t)] ·
(cid:17)

(cid:112)

dk

· [Vtxt, VSv,t ],

(5)

where dk denotes the dimensionality of the key vectors.

STGA encourages cross-view and temporal coherence,
forming the foundation for globally consistent multi-view
video editing. Unlike previous temporal-only extensions
of self-attention [15, 57], our STGA enables each frame
query to attend both spatially adjacent views and temporally
neighboring frames within its saptio-temporal patch. While
STGA operates locally within each sub-grid, the overlap-
ping sliding pattern naturally leads to implicit propagation
of fused information across adjacent sub-grids.

Vital Layer Range Selection. As illustrated in Fig. 7, ap-
plying STGA to all self-attention layers of MM-DiT [11,
54] leads to visual artifacts, as the STGA tends to over-
attend within the local spatio-temporal patch, resulting in
texture repetition and view-dependent inconsistencies [12].
While prior studies [3, 14, 24, 53] analyze layer impor-
tance in DiT-based models [39] by ranking individual lay-
ers. Instead, we investigate applying STGA across continu-
ous layer ranges to capture this cumulative effect. We em-
pirically observe that there is a vital layer range to apply
STGA for effectively enforcing multi-view and temporal
consistency while alleviating editing-quality degradation.
As shown in Fig. 3, applying STGA to the first 30 layers
achieves the best trade-off between consistency and fidelity,
providing significant improvements in both multi-view and

4

Figure 4. Qualitative Comparison. Dynamic-eDiTor enables more robust non-rigid content manipulation and achieves more complete
edits of the 4D scene. The top-row displays the original rendered frames, while the following rows show the edited 4DGS renderings
produced by each baseline. Our method (bottom-row) outperforms all baselines in both text alignment and overall editing fidelity, while
maintaining strong temporal and spatial consistency.

temporal coherence while maintaining editing quality.

4.1.2. Context Token Propagation (CTP)

While STGA achieves local cross-view and temporal co-
herence by jointly attending adjacent views and neighbor-
ing frames within the sub-grid, Context-Aware Propagation
ensures this coherence is globally distributed across entire
V ×T Grid. As the sub-grid slides along the defined traver-
sal path, we introduce Context Token Propagation (CTP),
which explicitly propagates context information. This en-
sures that the coherent feature representations that contain
spatial and temporal information computed by STGA in the
previous sub-grid Sprev are injected into the current sub-
grid Scurr, ensuring coherent feature flow, enforcing global
consistency and preventing information loss.

In this process, the token representation is defined as
ϕ(Sv,t) = STGA(Sv,t). We employ two Context Token
Propagation strategies: Full Token Inheritance and Flow-
guided Token Replacement. Full Token Inheritance is ap-
plied when the current sub-grid Scurr shares frames with
the previous sub-grid Sprev along the temporal axis (t =
1 → T − 1) or the spatial axis (v = 1 → V − 1). We
directly replace the entire current token ϕ(Scurr) in these
overlapped frames with previous token ϕ(Sprev).

For a sub-grid along the temporal axis, a defined traver-
sal path yields non-overlapped regions in the rightmost col-

umn of the sub-grid. Thus, we apply Flow-guided Token
Replacement to these regions, in which the tokens are re-
placed with tokens warped from the corresponding right-
most column regions of the previous sub-grid. To ensure
temporal alignment during warping, we estimate forward
and backward optical flow between frames ft and ft−1 us-
ing RAFT [47], and downsample the flow fields to match
the token resolution. For each spatial location (x, y), we use
the downsampled forward flow Ft→t−1(x, y) to backward-
warp the tokens from the previous patch:

ˆϕr(Sv,t) = Warp(cid:0)Ft→t−1(x, y), ϕr(Sv,t−1)(cid:1).
(6)
where ˆϕr(Sv,t) denotes the warped tokens in the rightmost
column of the patch. During the replacement, we compute a
validity mask M(x, y) via a forward–backward consistency
check, inspired by [34, 58], to ensure precise replacement.
With the mask M, tokens in valid regions are replaced by
the warped tokens, while those in invalid regions retain the
current frame’s tokens:

ϕr(Sv,t) = M ⊙ ˆϕr(Sv,t) + (1 − M) ⊙ ϕr(Sv,t),

(7)

where ⊙ denotes element-wise multiplication.

This unified propagation mechanism enables efficient
and robust propagation across both spatial and tempo-
ral dimensions. STGA provides locally coherent spatial-

5

“Change his clothes into a Superman costume”“Change the scene into a fire emergency”“Change his shirt into a white shirt with a tie”Instruct 4DGSCTRL-DOursInstruct 4D-to-4DSourceEditing Fidelity

User Study

Reconstruction Fidelity

Method

CLIPdir ↑ CLIPsim ↑

Overall
Quality (%)

Motion
Consist. (%)

Temporal
Consist. (%)

Multi-view
Consist. (%)

Prompt
Align. (%)

Identity
Preserv. (%)

PSNR ↑ SSIM ↑ LPIPS ↓

Instruct4D-to-4D [37]
Instruct-4DGS [27]
CTRL-D [18]

0.1077
0.1501
0.1498

0.6308
0.6342
0.6141

Ours

0.1849

0.6397

27.57
10.48
13.00

48.95

27.72
10.52
14.62

47.14

28.00
11.05
15.57

45.38

27.19
10.48
14.14

48.19

22.14
9.29
11.71

56.86

27.48
11.05
13.95

47.52

21.86
20.62
31.06

0.6978
0.6252
0.8498

0.2145
0.2869
0.0970

29.25

0.8064

0.1006

Table 1. Quantitative Comparison. The evaluation spans three aspects: editing fidelity, user preference, and reconstruction fidelity.
CLIP-based metrics [42] show that Dynamic-eDiTor achieves strong alignment with the editing prompts across 4D scenes, and user studies
indicate a clear preference for our results over the baselines in terms of semantic alignment, perceptual realism, and coherent motion.
Although reconstruction metrics (PSNR, SSIM [52], LPIPS [60]) are slightly lower, they remain competitive and do not detract from the
method’s overall superiority in semantic accuracy and perceptual edit quality.

temporal feature aggregation, while CTP propagates this
coherence globally across the entire Grid. As a whole,
they ensure consistent motion and geometry in multi-view
videos, significantly improving stability in 4D editing.

4.2. Direct 4D Scene Optimization

Our approach produces multi-view and temporally consis-
tent edited video frames, which can be directly used to opti-
mize the pre-trained 4D representation. In contrast to prior
works [18, 37] that rely on the Iterative Dataset Update
(IDU), we directly optimize the 4D Gaussian model G′
using all edited frames f edit
optimization objective is defined as:

edit
v,t across the entire Grid. The

G′
edit = arg min

G

(cid:88)

v,t∈V,T

(cid:13)
ˆfv,t − f edit
(cid:13)
(cid:13)
v,t

(cid:13)
(cid:13)
(cid:13) + Ltv,

(8)

where both loss terms follow the 4DGS [55].

5. Experiment

5.1. Experimental Setup

Dataset. We evaluate our method on the real-world multi-
view video dataset DyNeRF [33], which contains six dy-
namic scenes with 16-21 camera views capturing 10-second
videos at 30 FPS. To evaluate editing consistency under
sparse temporal sampling, we uniformly sample frames at
1FPS (160-210 frames per scene, compared to 4,800-6,300
frames at 30FPS). All experiments are conducted using 14
prompts covering all six scenes in the dataset.
Baselines. We compare our method against state-of-the-
art 4D scene editing approaches, including Instruct 4D-to-
4D [37], CTRL-D [18], and Instruct 4DGS [27]. Since our
task focuses on text-based scene editing, we reproduce all
baseline results using text prompt input only.

5.2. Implementation Details

Our method leverages the MM-DiT-based [11] image edit-
ing model, Qwen-Image-Edit [54] and 4D Gaussian Splat-
ting [55]. For evaluation, we use all camera views in the
dataset and hold out the final frame of each view as the test
set. We evaluate our rendered results on this test set. The

Figure 5. Qualitative Ablation Results. The model lacking both
components (top-left) suffers from severe artifacts and geometric
drift. Adding only STGA or only CTP progressively improves
the result, but still leaves residual motion blur and geometric drift.
Our full method (bottom-right) successfully ensuring the spatio-
temporal consistency to produce a stable and complete edit.

full 4D editing process takes approximately 51 minutes for
the “coffee martini” scene on a single NVIDIA H100 GPU.

5.3. Qualitative Results

Fig. 1 illustrates Dynamic-eDiTor’s ability to perform
multi-view temporal scene editing. Our model effectively
edits diverse scenes and local objects while maintaining
strong temporal and spatial consistency. Dynamic-eDiTor
is able to perform non-rigid appearance editing, semantic
local editing, and consistent stylization while still preserv-
ing motion consistency across viewpoints and over time.

In Fig. 4, we compare Dynamic-eDiTor with recent 4D
scene editing baselines [18, 27, 37]. We observe that most
baseline methods fail to handle non-rigid content manip-
ulation and are often limited to style-oriented edits. This
core limitation leads to significant artifacts, such as mo-
tion distortions, geometric drift, and incomplete editing re-
sults. These failures are evident across the examples. When
editing the scene into a “fire emergency”, all baselines fail
to generate plausible emergency-related elements, reveal-
ing weak text–scene alignment and incomplete editing. In
the second column, Instruct-4DGS struggles with non-rigid

6

Ours w/ CTPOurs w/o STGA, CTPOurs w/ STGAOurs"Change the scene into a charcoal drawing"2D Consistency

Reconstruction Fidelity

Editing Fidelity

STGA

CTP

Warp-Err 10−3 ↓

MEt3R 10−1 ↓

PSNR ↑

SSIM ↑

LPIPS ↓

CLIPdir ↑

CLIPsim ↑

-
✓
-

✓

-
-
✓

✓

56.98
38.64
29.44

28.94

1.0721
0.9277
1.0695

0.9074

26.14
28.08
28.74

29.25

0.7445
0.7875
0.8013

0.8064

0.1408
0.1122
0.1165

0.1006

0.1930
0.1872
0.1944

0.1849

0.5414
0.6407
0.6418

0.6397

Table 2. Ablation Study. Each component, Spatio-Temporal Sub-Grid Attention (STGA) and Context Token Propagation (CTP), helps
preserve temporal and multi-view consistency, improving the 4D reconstruction quality. Our method prioritizes a globally stable 4D
structure, yielding consistent temporal and spatial behavior and thus more robust reconstruction fidelity. Although CLIP-based metrics [42]
show a slight drop due to the trade-off between semantic alignment and spatio-temporal coherence, our method still produces more stable
and reliable 4D edits, avoiding the geometric and temporal artifacts seen in the ablated variants.

2D Consistency

Reconstruction Fidelity

Editing Fidelity

CTP-Full

CTP-Flow Warp-Err 10−3 ↓

MEt3R 10−1 ↓

PSNR ↑

SSIM ↑

LPIPS ↓

CLIPdir ↑

CLIPsim ↑

-
-
✓

✓

-
✓
-

✓

38.64
29.79
33.22

28.94

0.9277
0.9205
0.9094

0.9074

28.08
28.97
28.19

29.25

0.7875
0.7990
0.7906

0.8064

0.1122
0.1034
0.1089

0.1006

0.1872
0.1852
0.1865

0.1849

0.6407
0.6402
0.6400

0.6397

Table 3. Ablation Study: Context Token Propagation (CTP). This ablation study is conducted with STGA included to isolate the impact
of CTP. Full Token Inheritance (CTP-Full) and Flow-Guided Token Replacement (CTP-Flow) play a critical role in reinforcing temporal
and multi-view consistency, enabling more accurate reconstruction of the edited dynamic scene. Despite a slight trade-off in CLIP-based
metrics [42], CTP substantially improves spatio-temporal coherence and overall 4D editing fidelity.

editing, causing clear motion distortions around the hand.
Meanwhile, Instruct 4D-to-4D and CTRL-D introduce no-
ticeable artifacts such as facial color shifts and blurring.
In the third column, CTRL-D further demonstrates view-
point inconsistencies and produces blurred edited regions,
while other baselines result in incomplete edits.
Instruct
4D-to-4D fails to modify the target scene, incorrectly al-
tering surrounding objects. This indicates weak text align-
ment despite sharing the same diffusion backbone such as
InstructPix2Pix [4] as other baselines. Overall, Dynamic-
eDiTor outperforms all previous 4D scene editing methods
by achieving superior editing completeness and effectively
preserving temporal coherence and multi-view consistency,
resulting in high-quality dynamic scene edits.

5.4. Quantitative Results

Tab. 1 presents a quantitative comparison with prior 4D
scene editing methods, focusing on the 4D rendered image
quality. Our evaluation is structured into two categories:
text-prompt alignment and reconstruction fidelity.

To evaluate text-prompt alignment, we use CLIP-based
[42] metrics. Specifically, the CLIP text-image directional
similarity captures how changes in text captions correspond
to changes between the source and rendered images in CLIP
embedding space, while the CLIP text-image similarity di-
rectly measures alignment between the target text and ren-
dered frames. Our method surpasses all baselines in these
CLIP metrics, demonstrating that our rendered results are
significantly better aligned with the user’s intended edit.

To assess reconstruction fidelity, we report PSNR,

SSIM [52], and LPIPS [60]. These metrics are com-
puted between the final rendered test frames and the cor-
responding 2D edited target frames, measuring how faith-
fully the 4D model reconstructs the target edits. Although
Dynamic-eDiTor obtains slightly lower values than CTRL-
D on these reconstruction metrics, this highlights that our
method achieves a better balance by prioritizing faithful text
alignment and reliable 4D scene editing. This trade-off is
further supported by our vital layer analysis in Fig. 3.

Beyond reconstruction metrics, we evaluate perceptual
quality through a user study with 150 participants on Ama-
zon Mechanical Turk [1]. Participants were asked to com-
pare our final 4D rendered videos against baseline meth-
ods [18, 27, 37]. As shown in Tab. 1, our method consis-
tently outperforms the baselines in terms of overall visual
quality, motion consistency, temporal and multi-view con-
sistency, text-prompt alignment, and identity preservation.

5.5. Ablation Study

We conduct an ablation study on our Grid-based Spatio-
Temporal Propagation and Context Token Propagation.
2D Consistency. We first assess each component’s impact
on 2D temporal and multi-view consistency, a key factor
for high-quality 4D reconstruction. As shown in Fig. 6,
STGA strengthens semantic alignment and view consis-
tency, whereas CTP improves temporal coherence through
information propagation. Collectively, they yield notable
improvements in 2D spatial and temporal stability. The
quantitative results in Tab. 6 support these findings. Our
full method achieves superior spatio-temporal consistency,

7

Figure 6. Ablation Study: 2D Consistency. Each component
in our method strengthens temporal and multi-view consistency
in 2D editing. STGA improves semantic alignment and preserves
fine details across views, while CTP enhances coherence by prop-
agating information across neighboring frames.
evidenced by the lowest warping error [30] and MEt3R [2],
which further strengthens overall 4D fidelity.
4D Fidelity.
Fig. 5 demonstrates how improved 2D
consistency translates into higher-quality 4D scene edits.
Without our components,
the edited scene exhibits se-
vere motion artifacts, especially around the man’s hand,
along with background degradation and incorrect text align-
ment, such as failing to produce “charcoal drawing” colors.
Adding STGA reduces large-scale artifacts and stabilizes
dynamic motion, while incorporating CTP further refines
fine-grained details by leveraging temporal and multi-view
cues from previous grids. With all components combined,
Dynamic-eDiTor achieves consistent motion reconstruction
and editing, effectively eliminating geometric drift in the
4D rendered output. Tab. 6 reveals that each component
reinforces 4D fidelity. The PSNR, SSIM, and LPIPS scores
validate this, demonstrating that Dynamic-eDiTor delivers
highly coherent edits. We also note that CLIP-based met-
rics are slightly higher when STGA is removed. As men-
tioned in Sec. 4.1.1, this reflects the trade-off between se-
mantic alignment and spatio-temporal coherence. balanced,
spatio–temporally coherent 4D reconstruction, rather than
optimizing semantic alignment alone. Our method prior-
itizes a balanced, stable, and coherent 4D reconstruction,
whereas the ablated variant attains higher CLIP-based met-
rics by sacrificing this stability, resulting in geometrically
and temporally unstable reconstrution.
Context Token Propagation. We further ablate our Con-
text Token Propagation (CTP) components in Tab. 7. First,
removing only the Full Token Inheritance leads to reduced
2D multi-view consistency and lower fidelity in the 4D ren-
dered images. Next, removing only the Flow-guided To-
ken Replacement results in a significant drop in temporal

8

Figure 7. Qualitative Analysis of Vital Layer Range. Applying
STGA to all layers introduces visual artifacts across views and
time, while omitting STGA produces inconsistent multi-view and
temporal edits. Restricting STGA to the vital range yields the most
coherent and stable multi-view–time editing results.

consistency. Finally, removing the entire Context Token
Propagation mechanism (both components) causes a severe
degradation in performance, dramatically worsening both
2D consistency and 4D reconstruction fidelity. Similar to
the previous ablation, these results reflect the inherent trade-
off between semantic alignment and spatio-temporal coher-
ence, confirming that both the Full Token Inheritance and
Flow-guided Token Replacement are essential for achiev-
ing high-quality and consistent 4D editing.

6. Conclusion

We presented Dynamic-eDiTor, a training-free framework
for text-driven 4D scene editing that achieves spatially
and temporally consistent results across multi-view videos,
enabling stable optimization of 4D representations with
MM-DiT [11, 54] and 4DGS [55]. The core of our ap-
proach is Grid-based Spatio-Temporal Propagation, com-
bining Spatio-Temporal Sub-Grid Attention (STGA) for lo-
calized view-time fusion and Context Token Propagation
(CTP) for explicit global consistency. Together, these com-
ponents ensure coherent geometry and motion, and high-
fidelity dynamic edits. Extensive experiments on DyN-
eRF [33] demonstrate our method significantly outperforms
prior work in editing fidelity, temporal smoothness, and ro-
bustness. We believe Dynamic-eDiTor represents a notable
progression toward text-driven dynamic scene editing.
Limitation. While Dynamic-eDiTor effectively enforces
multi-view and temporal consistency during text-driven ed-
its, it is less suitable for large-scale geometric alterations
such as substantial motion reconfiguration or topology-
changing edits. Since our framework operates by propagat-
ing spatio-temporal features without modeling geometric
deformation, edits that require significant structural changes
remain challenging. Extending our approach to handle
more drastic motion editing or geometry-changing transfor-
mations represents an important direction for future work.

Ours w/o STGA, CTP“Make the scene look like a volcano with glowing lava reflection”OursOurs w/ STGAOurs w/ CTPCam 16 / t = 6Cam 16 / t = 7Cam 12 / t = 4Cam 12 / t = 5All Layersw/ STGAVital Layer [0-30]w/ STGAW/o STGA“Change him into a skeleton character”7. Acknowledgement

This work is partially supported by the NSF under the
Future of Work at the Human-Technology Frontier (FW-
HTF) 1839971 and Partnership for Innovation (NSF PFI
2329804). The authors also acknowledge the Feddersen
Distinguished Professorship Funds. Additional support for
this work is partially funded by the Culture, Sports, and
Tourism R&D Program through the Korea Creative Content
Agency grant funded by the Ministry of Culture, Sports and
Tourism in 2024 (International Collaborative Research and
Global Talent Development for the Development of Copy-
right Management and Protection Technologies for Gen-
erative AI, RS-2024-00345025, 25%), by the Korea gov-
ernment(MSIT) the National Research Foundation of Ko-
rea(NRF) grant funded (RS-2025-00521602), the Institute
of Information & Communications Technology Planning
& Evaluation (IITP)(RS-2019-II190079, 1%), and Artifi-
cial intelligence industrial convergence cluster development
project funded by the Ministry of Science and ICT(MSIT,
Korea) & Gwangju Metropolitan City. Any opinions, find-
ings, and conclusions expressed in this material are those of
the authors and do not necessarily reflect the views of the
funding agency.

References

[1] Amazon mechanical turk. https://www.mturk.com/,

2005. 7, 2

[2] Mohammad Asim, Christopher Wewer, Thomas Wimmer,
Bernt Schiele, and Jan Eric Lenssen. Met3r: Measuring
multi-view consistency in generated images. In Proceedings
of the Computer Vision and Pattern Recognition Conference,
pages 6034–6044, 2025. 4, 8, 1

[3] Omri Avrahami, Or Patashnik, Ohad Fried, Egor Nemchi-
nov, Kfir Aberman, Dani Lischinski, and Daniel Cohen-Or.
Stable flow: Vital layers for training-free image editing. In
Proceedings of the Computer Vision and Pattern Recognition
Conference, pages 7877–7888, 2025. 4

[4] Tim Brooks, Aleksander Holynski, and Alexei A Efros. In-
structpix2pix: Learning to follow image editing instructions.
In Proceedings of the IEEE/CVF conference on computer vi-
sion and pattern recognition, pages 18392–18402, 2023. 2,
3, 7, 1

[5] Qi Cai, Jingwen Chen, Yang Chen, Yehao Li, Fuchen Long,
Yingwei Pan, Zhaofan Qiu, Yiheng Zhang, Fengbin Gao,
Peihan Xu, et al. Hidream-i1: A high-efficient image gen-
erative foundation model with sparse diffusion transformer.
arXiv preprint arXiv:2505.22705, 2025. 2

[6] Minghao Chen, Iro Laina, and Andrea Vedaldi. Dge: Di-
rect gaussian 3d editing by consistent multi-view editing.
In European Conference on Computer Vision, pages 74–92.
Springer, 2024. 2

[7] Wilfrid J Dixon and Alexander M Mood. The statistical
sign test. Journal of the American Statistical Association,
41(236):557–566, 1946. 3

[8] Hyungjun Doh, Dong In Lee, Seunggeun Chi, Pin-Hao
Huang, Kwonjoon Lee, Sangpil Kim, and Karthik Ramani.
Occlusion-aware temporally consistent amodal completion
for 3d human-object interaction reconstruction. In Proceed-
ings of the 33rd ACM International Conference on Multime-
dia, pages 52–61, 2025. 2

[9] Jiahua Dong and Yu-Xiong Wang.

Vica-nerf: View-
consistency-aware 3d editing of neural radiance fields.
Advances in Neural Information Processing Systems, 36:
61466–61477, 2023. 2

[10] Alexey Dosovitskiy. An image is worth 16x16 words:
Transformers for image recognition at scale. arXiv preprint
arXiv:2010.11929, 2020. 2

[11] Patrick Esser, Sumith Kulal, Andreas Blattmann, Rahim
Entezari, Jonas M¨uller, Harry Saini, Yam Levi, Dominik
Lorenz, Axel Sauer, Frederic Boesel, et al. Scaling recti-
fied flow transformers for high-resolution image synthesis.
In Forty-first international conference on machine learning,
2024. 1, 2, 3, 4, 6, 8

[12] Haoran Feng, Zehuan Huang, Lin Li, Hairong Lv, and Lu
Sheng. Personalize anything for free with diffusion trans-
former. arXiv preprint arXiv:2503.12590, 2025. 4

[13] Hang Gao, Ruilong Li, Shubham Tulsiani, Bryan Russell,
and Angjoo Kanazawa. Dynamic novel-view synthesis: A
reality check. In NeurIPS, 2022. 5

[14] Sicheng Gao, Nancy Mehta, Zongwei Wu, and Radu Timo-
fte. Ditvr: Zero-shot diffusion transformer for video restora-
tion. arXiv preprint arXiv:2508.07811, 2025. 4

[15] Michal Geyer, Omer Bar-Tal, Shai Bagon, and Tali Dekel.
Tokenflow: Consistent diffusion features for consistent video
editing. arXiv preprint arXiv:2307.10373, 2023. 4

[16] Ian J Goodfellow, Jean Pouget-Abadie, Mehdi Mirza, Bing
Xu, David Warde-Farley, Sherjil Ozair, Aaron Courville, and
Yoshua Bengio. Generative adversarial nets. Advances in
neural information processing systems, 27, 2014. 3

[17] Ayaan Haque, Matthew Tancik, Alexei A Efros, Aleksander
Holynski, and Angjoo Kanazawa. Instruct-nerf2nerf: Edit-
In Proceedings of the
ing 3d scenes with instructions.
IEEE/CVF international conference on computer vision,
pages 19740–19750, 2023. 2, 1

[18] Kai He, Chin-Hsuan Wu, and Igor Gilitschenski. Ctrl-d:
Controllable dynamic 3d scene editing with personalized 2d
diffusion. In Proceedings of the Computer Vision and Pat-
tern Recognition Conference, pages 26630–26640, 2025. 2,
3, 6, 7, 1

[19] Amir Hertz, Ron Mokady, Jay Tenenbaum, Kfir Aberman,
Yael Pritch, and Daniel Cohen-Or. Prompt-to-prompt im-
arXiv preprint
age editing with cross attention control.
arXiv:2208.01626, 2022. 2

[20] Edward J Hu, Yelong Shen, Phillip Wallis, Zeyuan Allen-
Zhu, Yuanzhi Li, Shean Wang, Lu Wang, Weizhu Chen, et al.
Lora: Low-rank adaptation of large language models. ICLR,
1(2):3, 2022. 1

[21] Dadong Jiang, Zhihui Ke, Xiaobo Zhou, Tie Qiu, Xidong
Shi, and Hao Yan. 4d-editor: Interactive object-level editing
in dynamic neural radiance fields via semantic distillation.
In 2025 International Conference on 3D Vision (3DV), pages
702–712. IEEE, 2025. 3

9

[22] Nazmul Karim, Hasan Iqbal, Umar Khalid, Chen Chen, and
Jing Hua. Free-editor: zero-shot text-driven 3d scene editing.
In European Conference on Computer Vision, pages 436–
453. Springer, 2024. 2

[23] Bernhard Kerbl, Georgios Kopanas, Thomas Leimk¨uhler,
and George Drettakis. 3d gaussian splatting for real-time
radiance field rendering. ACM Trans. Graph., 42(4):139–1,
2023. 1, 2, 3

[24] Min-Jung Kim, Dongjin Kim, Seokju Yun, and Jaegul
Choo. Tv-live: Training-free, text-guided video editing
arXiv preprint
via layer informed vitality exploitation.
arXiv:2506.07205, 2025. 4

[25] Diederik P Kingma. Adam: A method for stochastic opti-

mization. arXiv preprint arXiv:1412.6980, 2014. 1

[26] Tobias Kirschstein, Javier Romero, Artem Sevastopolsky,
Matthias Nießner, and Shunsuke Saito. Avat3r: Large an-
imatable gaussian reconstruction model for high-fidelity 3d
head avatars. arXiv preprint arXiv:2502.20220, 2025. 2
[27] Joohyun Kwon, Hanbyel Cho, and Junmo Kim. Efficient
dynamic scene editing via 4d gaussian-based static-dynamic
separation. In Proceedings of the Computer Vision and Pat-
tern Recognition Conference, pages 26855–26865, 2025. 2,
3, 6, 7, 1

[28] Black Forest Labs. Flux. https://github.com/

black-forest-labs/flux, 2024. 2

[29] Black Forest Labs, Stephen Batifol, Andreas Blattmann,
Frederic Boesel, Saksham Consul, Cyril Diagne, Tim Dock-
horn, Jack English, Zion English, Patrick Esser, Sumith Ku-
lal, Kyle Lacey, Yam Levi, Cheng Li, Dominik Lorenz, Jonas
M¨uller, Dustin Podell, Robin Rombach, Harry Saini, Axel
Sauer, and Luke Smith. Flux.1 kontext: Flow matching
for in-context image generation and editing in latent space,
2025. 2

[30] Wei-Sheng Lai, Jia-Bin Huang, Oliver Wang, Eli Shechtman,
Ersin Yumer, and Ming-Hsuan Yang. Learning blind video
temporal consistency. In Proceedings of the European con-
ference on computer vision (ECCV), pages 170–185, 2018.
4, 8, 2

[31] Dong In Lee, Hyeongcheol Park, Jiyoung Seo, Eunbyung
Park, Hyunje Park, Ha Dam Baek, Sangheon Shin, Sangmin
Kim, and Sangpil Kim. Editsplat: Multi-view fusion and
attention-guided optimization for view-consistent 3d scene
In Proceedings of the
editing with 3d gaussian splatting.
Computer Vision and Pattern Recognition Conference, pages
11135–11145, 2025. 2

[32] Vincent Leroy, Yohann Cabon, and J´erˆome Revaud. Ground-
ing image matching in 3d with mast3r. In European Confer-
ence on Computer Vision, pages 71–91. Springer, 2024. 1

[33] Tianye Li, Mira Slavcheva, Michael Zollhoefer, Simon
Green, Christoph Lassner, Changil Kim, Tanner Schmidt,
Steven Lovegrove, Michael Goesele, Richard Newcombe,
et al. Neural 3d video synthesis from multi-view video. In
Proceedings of the IEEE/CVF conference on computer vi-
sion and pattern recognition, pages 5521–5531, 2022. 2, 6,
8

sus loss. In Proceedings of the AAAI conference on artificial
intelligence, 2018. 5

[35] Chenlin Meng, Yutong He, Yang Song, Jiaming Song, Jia-
jun Wu, Jun-Yan Zhu, and Stefano Ermon. Sdedit: Guided
image synthesis and editing with stochastic differential equa-
tions. arXiv preprint arXiv:2108.01073, 2021. 2

[36] Ben Mildenhall, Pratul P Srinivasan, Matthew Tancik,
Jonathan T Barron, Ravi Ramamoorthi, and Ren Ng. Nerf:
Representing scenes as neural radiance fields for view syn-
thesis. Communications of the ACM, 65(1):99–106, 2021. 1,
2

[37] Linzhan Mou, Jun-Kun Chen, and Yu-Xiong Wang.

In-
struct 4d-to-4d: Editing 4d scenes as pseudo-3d scenes using
2d diffusion. In Proceedings of the IEEE/CVF Conference
on Computer Vision and Pattern Recognition, pages 20176–
20185, 2024. 2, 3, 6, 7, 1

[38] Maxime Oquab, Timoth´ee Darcet, Th´eo Moutakanni, Huy
Vo, Marc Szafraniec, Vasil Khalidov, Pierre Fernandez,
Daniel Haziza, Francisco Massa, Alaaeldin El-Nouby, et al.
Dinov2: Learning robust visual features without supervision.
arXiv preprint arXiv:2304.07193, 2023. 1

[39] William Peebles and Saining Xie. Scalable diffusion models
with transformers. In Proceedings of the IEEE/CVF inter-
national conference on computer vision, pages 4195–4205,
2023. 2, 4

[40] Ben Poole, Ajay Jain, Jonathan T Barron, and Ben Milden-
hall. Dreamfusion: Text-to-3d using 2d diffusion. arXiv
preprint arXiv:2209.14988, 2022. 3, 1

[41] Albert Pumarola, Enric Corona, Gerard Pons-Moll, and
Francesc Moreno-Noguer. D-nerf: Neural radiance fields
for dynamic scenes. In Proceedings of the IEEE/CVF con-
ference on computer vision and pattern recognition, pages
10318–10327, 2021. 1

[42] Alec Radford, Jong Wook Kim, Chris Hallacy, Aditya
Ramesh, Gabriel Goh, Sandhini Agarwal, Girish Sastry,
Amanda Askell, Pamela Mishkin, Jack Clark, et al. Learning
transferable visual models from natural language supervi-
sion. In International conference on machine learning, pages
8748–8763. PmLR, 2021. 4, 6, 7, 2, 5

[43] Olaf Ronneberger, Philipp Fischer, and Thomas Brox. U-
net: Convolutional networks for biomedical image segmen-
tation. In International Conference on Medical image com-
puting and computer-assisted intervention, pages 234–241.
Springer, 2015. 2

[44] Nataniel Ruiz, Yuanzhen Li, Varun Jampani, Yael Pritch,
Michael Rubinstein, and Kfir Aberman. Dreambooth: Fine
tuning text-to-image diffusion models for subject-driven
In Proceedings of the IEEE/CVF conference
generation.
on computer vision and pattern recognition, pages 22500–
22510, 2023. 3

[45] Ruizhi Shao, Jingxiang Sun, Cheng Peng, Zerong Zheng,
Boyao Zhou, Hongwen Zhang, and Yebin Liu. Control4d:
In Proceedings of
Efficient 4d portrait editing with text.
the IEEE/CVF Conference on Computer Vision and Pattern
Recognition, pages 4556–4567, 2024. 3

[34] Simon Meister, Junhwa Hur, and Stefan Roth. Unflow: Un-
supervised learning of optical flow with a bidirectional cen-

[46] Liangchen Song, Anpei Chen, Zhong Li, Zhang Chen, Lele
Chen, Junsong Yuan, Yi Xu, and Andreas Geiger. Nerf-

10

In Proceedings of the IEEE/CVF Conference
matching.
on Computer Vision and Pattern Recognition, pages 8121–
8130, 2022. 5

[59] Ziyi Yang, Xinyu Gao, Wen Zhou, Shaohui Jiao, Yuqing
Zhang, and Xiaogang Jin. Deformable 3d gaussians for
high-fidelity monocular dynamic scene reconstruction. arXiv
preprint arXiv:2309.13101, 2023. 2, 5

[60] Richard Zhang, Phillip Isola, Alexei A Efros, Eli Shecht-
man, and Oliver Wang. The unreasonable effectiveness of
deep features as a perceptual metric. In Proceedings of the
IEEE conference on computer vision and pattern recogni-
tion, pages 586–595, 2018. 6, 7, 2

[61] Canyu Zhao, Xiaoman Li, Tianjian Feng, Zhiyue Zhao, Hao
Chen, and Chunhua Shen. Tinker: Diffusion’s gift to 3d–
multi-view consistent editing from sparse inputs without per-
scene optimization. arXiv preprint arXiv:2508.14811, 2025.
2

[62] Zhe Zhu, Honghua Chen, Peng Li, and Mingqiang Wei.
Coreeditor: Consistent 3d editing via correspondence-
arXiv preprint arXiv:2508.11603,
constrained diffusion.
2025. 2

[63] Qi Zuo, Xiaodong Gu, Yuan Dong, Zhengyi Zhao, Weihao
Yuan, Lingteng Qiu, Liefeng Bo, and Zilong Dong. High-
fidelity 3d textured shapes generation by sparse encoding and
adversarial decoding. In European Conference on Computer
Vision, pages 52–69. Springer, 2024. 2

player: A streamable dynamic scene representation with de-
composed neural radiance fields. IEEE Transactions on Visu-
alization and Computer Graphics, 29(5):2732–2742, 2023.
2

[47] Zachary Teed and Jia Deng. Raft: Recurrent all-pairs field
transforms for optical flow. In European conference on com-
puter vision, pages 402–419. Springer, 2020. 2, 5

[48] Ashish Vaswani, Noam Shazeer, Niki Parmar, Jakob Uszko-
reit, Llion Jones, Aidan N Gomez, Łukasz Kaiser, and Illia
Polosukhin. Attention is all you need. Advances in neural
information processing systems, 30, 2017. 2

[49] Patrick von Platen, Suraj Patil, Anton Lozhkov, Pedro
Cuenca, Nathan Lambert, Kashif Rasul, Mishig Davaadorj,
Dhruv Nair, Sayak Paul, William Berman, Yiyi Xu, Steven
Liu, and Thomas Wolf. Diffusers: State-of-the-art diffu-
sion models. https://github.com/huggingface/
diffusers, 2022. 1

[50] Junjie Wang, Jiemin Fang, Xiaopeng Zhang, Lingxi Xie, and
Qi Tian. Gaussianeditor: Editing 3d gaussians delicately
with text instructions. In Proceedings of the IEEE/CVF con-
ference on computer vision and pattern recognition, pages
20902–20911, 2024. 2

[51] Yuxuan Wang, Xuanyu Yi, Zike Wu, Na Zhao, Long Chen,
and Hanwang Zhang. View-consistent 3d editing with gaus-
sian splatting. In European conference on computer vision,
pages 404–420. Springer, 2024. 2

[52] Zhou Wang, Alan C Bovik, Hamid R Sheikh, and Eero P Si-
moncelli. Image quality assessment: from error visibility to
structural similarity. IEEE transactions on image processing,
13(4):600–612, 2004. 6, 7, 2

[53] Tianyi Wei, Yifan Zhou, Dongdong Chen, and Xingang Pan.
Freeflux: Understanding and exploiting layer-specific roles
arXiv
in rope-based mmdit for versatile image editing.
preprint arXiv:2503.16153, 2025. 4

[54] Chenfei Wu, Jiahao Li, Jingren Zhou, Junyang Lin, Kaiyuan
Gao, Kun Yan, Sheng-ming Yin, Shuai Bai, Xiao Xu, Yilei
Chen, et al. Qwen-image technical report. arXiv preprint
arXiv:2508.02324, 2025. 1, 2, 3, 4, 6, 8

[55] Guanjun Wu, Taoran Yi, Jiemin Fang, Lingxi Xie, Xiaopeng
Zhang, Wei Wei, Wenyu Liu, Qi Tian, and Xinggang Wang.
4d gaussian splatting for real-time dynamic scene rendering.
In Proceedings of the IEEE/CVF conference on computer vi-
sion and pattern recognition, pages 20310–20320, 2024. 1,
2, 3, 6, 8

[56] Jing Wu, Jia-Wang Bian, Xinghui Li, Guangrun Wang, Ian
Reid, Philip Torr, and Victor Adrian Prisacariu. Gaussctrl:
Multi-view consistent text-driven 3d gaussian splatting edit-
ing. In European Conference on Computer Vision, pages 55–
71. Springer, 2024. 2

[57] Jay Zhangjie Wu, Yixiao Ge, Xintao Wang, Stan Weixian
Lei, Yuchao Gu, Yufei Shi, Wynne Hsu, Ying Shan, Xiaohu
Qie, and Mike Zheng Shou. Tune-a-video: One-shot tuning
of image diffusion models for text-to-video generation.
In
Proceedings of the IEEE/CVF international conference on
computer vision, pages 7623–7633, 2023. 4

[58] Haofei Xu, Jing Zhang, Jianfei Cai, Hamid Rezatofighi, and
Dacheng Tao. Gmflow: Learning optical flow via global

11

Dynamic-eDiTor: Training-Free Text-Driven 4D Scene Editing with Multimodal
Diffusion Transformer

Supplementary Material

Overview

This supplementary material provides additional details,
analyses, and experimental results for our proposed method,
Dynamic-eDiTor.

• Fig. 11 and Fig. 12 present additional qualitative results,
including extended comparisons with baseline methods.

• Sec. A and Sec. B provide further implementation details
and descriptions of all evaluation metrics used in our ex-
periments.

• Sec. C summarizes the user study protocol and provides

a detailed analysis of participant responses.

• Sec. D details our Grid-based Spatio-Temporal Propaga-
tion mechanism, including Asymmetric Traversal Strat-
egy and the accompanying algorithm in Algorithm 1.

• Sec. E offers an extended analysis of the vital layer range

for Spatio-Temporal Sub-Grid Attention (STGA).

• Sec. F contains additional ablation studies analyzing

Asymmetric Traversal Strategy of Dynamic-eDiTor.

• Sec. G presents additional qualitative results in the
monocular video setting of 4D Gaussian Splatting
(4DGS) [55].

A. Implementation Details

For each scene, we first train the source 4D Gaussian
Splatting [55] representation for 30,000 iterations using the
Adam optimizer [25] with the same learning rate schedule
as 4DGS. During the editing stage, we optimize the model
for 20,000 iterations using the edited frames, following the
original 4DGS hyperparameter configuration. All exper-
iments are conducted on an NVIDIA H100 GPU; how-
ever, by employing local caching for Temporal Context To-
ken Replacement, our method also runs efficiently on an
NVIDIA A6000 GPU.

For the 2D MM-DiT [11, 54] image editor, we uti-
lize Qwen-Image-Edit [54] from the Diffusers library [49].
To enhance computational efficiency, we incorporate the
LoRA [20] weight Qwen-Image-Lightning-8steps-V1.1.
All input images are resized to 768 × 768 before process-
ing.

For baseline comparisons, we follow the official im-
Instruct4D-to-4D [37] and Instruct-
plementations of
4DGS [27], since both are text-driven 4D editing methods
comparable to ours. CTRL-D [18] requires an additional

Algorithm 1 Asymmetric Sub-Grid Traversal

Require: Camera–time grid Grid = {fv,t} of size V × T
Ensure: Ordered list of sub-grids Ω = {S (k)}

▷ Initialize empty sub-grid sequence

1: Ω ← [ ]
2: for v = 0 to V − 2 do
3:

4:
5:
6:
7:
8:
9:

if v is even or v = V − 2 then ▷ Temporal sweep

for t = 0 to T − 2 do

Sv,t ← {fv,t, fv+1,t, fv,t+1, fv+1,t+1}
Append Sv,t to Ω

end for

else

▷ Cross-view alignment at t = 0

Sv,0 ← {fv,0, fv+1,0, fv,1, fv+1,1}
Append Sv,0 to Ω

end if

10:
11:
12: end for
13: return Ω

edited reference image that must be produced by choos-
ing one of several diffusion-based editing modes, such as
image-prompt editing, text-prompt editing, or mask-based
editing, before fine-tuning its InstructPix2Pix [4] backbone.
To ensure a fair and consistent comparison, we fix this pre-
editing stage to use the standard InstructPix2Pix image ed-
itor, which is the backbone originally used in CTRL-D,
when generating the reference edited image.

B. Metric

To evaluate Dynamic-eDiTor, we use a combination of 2D
consistency, 4D editing fidelity, and 4D reconstruction fi-
delity metrics.

For 2D consistency, we evaluate both temporal and
multi-view stability. Our 4D editing baselines such as
Instruct4D-to-4D [37] and CTRL-D [18] rely on Iterative
Dataset Update (IDU)[17], and Instruct-4DGS[27] uses an
SDS-based [40] optimization strategy. However, these ap-
proaches do not generate temporally aligned or viewpoint-
consistent 2D edited frames. Their updates are stochastic
and occur directly in 3D or 4D space, which makes extract-
ing coherent multi-view video sequences infeasible. There-
fore, 2D consistency metrics cannot be fairly compared with
these baselines and are used only within our ablation stud-
ies.
• MEt3R [2]: Evaluates multi-view consistency by com-
paring feature similarity between view-warped images.
We employ the official MEt3R metric with MASt3R [32],
DINOv2 [38] (FeatUp) features, 448 image resolution,

1

Figure 8. Qualitative Results in Monocular video setting. We evaluate the applicability of Dynamic-eDiTor in the challenging monoc-
ular video setting, where only a single moving-camera sequence is available and no multi-view redundancy exists. Using Deformable 3D
Gaussian Splatting [59] as the underlying 4D representation, our method successfully performs text-driven appearance and object manipu-
lations while maintaining stable geometry and consistent motion over time.

and cosine similarity. Lower values indicate more coher-
ent appearance across viewpoints.

• Warping Error [30]: Measures temporal consistency
by computing the discrepancy between frame ft and
the optical-flow–warped version of frame ft−1 using
RAFT [47]. Lower scores indicate smoother temporal
alignment and fewer motion artifacts.

For 4D editing fidelity, we adopt CLIP-based met-
rics [42]. We compute both CLIP text-image directional
similarity and CLIP text-image similarity using the ren-
dered images produced by the edited 4D scene. The di-
rectional similarity evaluates whether the change described
by the text prompt corresponds to the transformation from
the source image to the edited rendering in CLIP embed-
ding space. The CLIP text-image similarity, on the other
hand, directly measures how well the rendered frames se-
mantically align with the target text prompt.

For 4D reconstruction fidelity, we report PSNR,
SSIM [52], and LPIPS [60], following prior works [8, 26,
27, 63]. All three metrics are computed between the edited
test-view image and the rendered test-view image from the
same camera viewpoint, enabling a direct comparison of re-

construction quality.

C. User Study Detail

To compare the editing performance of Dynamic-eDiTor
against baseline methods, we conducted a user study with
150 participants on Amazon Mechanical Turk [1]. Each
participant evaluated 14 scenarios, and for each scenario,
they compared the 4D rendered video results produced by
four systems across six subjective dimensions, as illustrated
in Fig. 13. We designed six evaluation questions covering
prompt alignment (Q1), temporal consistency (Q2), view-
point consistency (Q3), motion consistency (Q4), identity
preservation (Q5), and overall visual quality (Q6). For each
dimension, participants selected the system they judged to
perform best. To reduce human bias, the presentation order
of the four systems was randomized for every question.

For analysis, we first counted how many times Dynamic-
eDiTor was selected across the 14 scenarios and compared
it with the best-performing baseline (best baseline) on each
dimension. The results show that Dynamic-eDiTor consis-
tently outperformed the best baseline across all six evalu-
ation dimensions. For example, on overall quality (Q6),

2

Source“Turn the cat into a lion”“Turn the cat into a White persian”“Turn the cat into a Van Gogh painting”Novel 4D Renderings from Deformable 3D Gaussians2D Consistency

Reconstruction Fidelity

Editing Fidelity

AGT STGA

Local
Warp-Err 10−3

↓

Global
Warp-Err 10−3

↓

-
-
✓

-
✓
✓

56.98
34.56
38.64

58.47
42.86
42.33

Local
MEt3R 10−1 ↓
1.0721
0.9266
0.9277

Global

MEt3R 10−1 ↓ PSNR ↑ SSIM ↑ LPIPS ↓ CLIPdir ↑ CLIPsim ↑
0.6414
0.6499
0.6407

0.1930
0.1876
0.1872

0.7445
0.7793
0.7875

0.1408
0.1160
0.1122

1.4312
1.2984
1.2953

26.14
27.84
28.08

Table 4. Ablation Study: Asymmetric Sub-Grid Traversal (AGT). This evaluation is conducted without CTP to isolate the impact of
Asymmetric Sub-Grid Traversal (AGT). The results show that sub-grids without AGT achieve slightly better local consistency metrics
because all frames within each sub-grid are updated independently. However, the lack of linkage between sub-grids introduces discontinu-
ities, weakening overall 4D reconstruction fidelity. In contrast, applying AGT improves global consistency by overlapping frames across
sub-grids, even at the cost of some local editing precision, as it enables effective information propagation. This leads to more stable and
reliable 4D edits, demonstrating that global consistency is ultimately more critical for 4D reconstruction fidelity.

Dynamic-eDiTor achieved an average selection rate of 0.49,
compared to 0.28 for the best baseline (Instruct4d [37]).
The advantage is even more pronounced for prompt align-
ment (Q1), with selection rates of 0.57 vs. 0.22 (Instruct4d).
For other questions, Dynamic-eDiTor’s average selection
rate exceeded the best baseline by approximately 0.17–0.21,
demonstrating stable and comprehensive improvements.

To examine whether these differences were statistically
significant, we performed a two-sided signed [7] test for
each question, pairing each participant’s selection ratio for
Dynamic-eDiTor with that of the best baseline. All six di-
mensions yielded p-values far below 0.01, specifically: Q1
(p = 8.88 × 10−16), Q2 (p = 5.43 × 10−3), Q3 (p =
4.49×10−5), Q4 (p = 1.41×10−4), Q5 (p = 9.33×10−5),
and Q6 (p = 2.10 × 10−5).

These results confirm that human evaluators consistently
prefer Dynamic-eDiTor over the best baseline. The static
significance also reveals that the gains are robust rather than
due to random variation.

D. Asymmetric Sub-Grid Traversal with Over-

lapping Structure

In the main paper, Grid-based Spatio-Temporal Propaga-
tion is introduced as a mechanism that performs local fu-
sion via Spatio-Temporal Sub-Grid Attention (STGA) and
global propagation via Context Token Propagation (CTP).
In this section, we provide additional details on how the
camera–time grid Grid is traversed and how overlapping
sub-grids are constructed to enable stable spatio-temporal
propagation. Algorithm 1 formalizes the sub-grid genera-
tion process used in our implementation.

D.1. Overlapping Sub-Grids

Since neighboring sub-grids share frames on their bound-
aries, they form an overlapping tiling of the camera–time
grid. This overlap is crucial for CTP: the shared regions act
as “anchors” through which coherent token representations
can be propagated from one sub-grid to the next.

Figure 9. Ablation Study: Asymmetric Sub-Grid Traversal
(AGT). This qualitative result clearly demonstrates that AGT pre-
serves global multi-view and temporal consistency. Without AGT,
noticeable discontinuities appear between sub-grids.

D.2. Asymmetric Traversal Strategy

Rather than processing all Sv,t in a simple raster-scan or-
der, we adopt an asymmetric traversal strategy that balances
temporal propagation and cross-view alignment.

Concretely, we iterate over camera indices v =
0, . . . , V −2, and for each v we choose a different tempo-
ral traversal pattern:
• For even camera indices (and the last camera pair v =
V −2), we perform a full temporal sweep, generating sub-
grids Sv,t for all t ∈ [0, T −2]. This encourages strong
temporal propagation along the time axis.

• For odd camera indices, we generate only Sv,0 (i.e., using
the first two time steps t = 0, 1). This enforces cross-view
alignment between neighboring cameras while avoiding
redundant temporal passes.
The resulting traversal order can be summarized as fol-
lows: even-indexed camera rows perform dense temporal
coverage, while odd-indexed rows act as cross-view bridges
at the initial time step. This pattern yields an overlapping
chain of sub-grids that spans the entire V × T grid, ensur-
ing that information fused by STGA in one region can be
propagated to distant regions through CTP.

3

Ours w/ AGT, STGAOurs w/oAGT, STGA“Change his clothes into a Superman costume”Ours w/STGACam 2 / t = 7Cam 2 / t = 8Cam 4 / t = 7Cam 4 / t = 8D.3. Effect on STGA and CTP

This asymmetric, overlapping traversal has two key effects:

• Local fusion via STGA. Within each Sv,t, STGA jointly
attends over adjacent views and neighboring time steps,
producing locally coherent spatio-temporal features. Due
to the overlapping structure, boundary frames participate
in multiple sub-grids, implicitly coupling neighboring re-
gions.

• Global propagation via CTP. CTP operates along the
traversal order Ω, propagating tokens from Sprev to Scurr
through inherited and flow-guided token replacement.
Since the sub-grids overlap in both view and time, this
propagation forms a connected path over the entire grid,
enabling the fused information to spread globally while
respecting camera–time structure.

Together, the asymmetric traversal and overlapping sub-
grids provide a principled backbone for Grid-based Spatio-
Temporal Propagation, ensuring that local STGA fusion and
global CTP propagation jointly enforce consistent editing
across all views and time steps.

E. Vital Layer Range Analysis for STGA

In the main paper, we apply Spatio-Temporal Sub-Grid At-
tention (STGA) only to a vital layer range of MM-DiT in or-
der to enhance spatio-temporal consistency without overly
harming editing fidelity. Here, we provide a more detailed
quantitative analysis of this design choice.

Experimental setup. We conduct a systematic study on
the DyNeRF dataset using 3 scenes sampled at 1 FPS and
5 editing prompts per scene (15 sequences in total). For
each configuration, we enable STGA on a different continu-
ous range of MM-DiT layers and keep all other components
fixed. We report (i) Warping Error↓ [30] for temporal con-
sistency, (ii) MEt3R↓ [2] for multi-view consistency, and
(iii) CLIP Text-Image Directional Similarity↑ (CLIPdir) [42]
for editing fidelity.

Effect of early-layer STGA. Without STGA, both Warp-
ing Error and MEt3R are the worst (46.37 and 1.22), in-
dicating pronounced temporal flicker and cross-view in-
consistency. As we progressively introduce STGA from
shallow layers (0–9, 0–19, 0–29), both consistency metrics
steadily improve. In particular, enabling STGA on the first
30 layers (0–29) yields a strong reduction in temporal and
multi-view error (Warping Error 30.90, MEt3R 0.99), while
preserving a relatively high CLIPdir score (0.088). This con-
figuration achieves the best overall trade-off: it significantly
enhances spatio-temporal coherence compared to the base-
line, yet maintains competitive editing fidelity.

Layer Range Warp-Err 10−3 ↓ MEt3R 10−1 ↓ CLIPdir ↑

W/o STGA
0–9
0–19
0–29
0–39
25–35
20–40
15–45
10–50
49–59
39–59
29–59
19–59
All layers

46.37
32.54
32.25
30.90
28.32
37.47
37.41
28.96
38.81
41.06
41.82
39.49
41.74
41.25

1.221
1.022
1.006
0.993
0.956
1.578
1.581
1.321
1.538
1.270
1.279
1.250
1.272
1.265

0.1111
0.1014
0.0946
0.0879
0.0468
0.0693
0.0683
0.0863
0.0661
0.0704
0.0703
0.0829
0.0694
0.0689

Table 5. Detailed vital layer range analysis for STGA. This
table reports the exact numerical values corresponding to the trend
shown in Figure 3 of the main paper.

Applying STGA too deep. Extending STGA too aggres-
sively into deeper layers (e.g., 0–39 or mid-to-deep ranges
such as 25–35, 20–40, 10–50, or 19–59) further reduces
or even oscillates consistency metrics, but at the cost of a
substantial drop in CLIPdir. For example, 0–39 attains the
lowest Warping Error and MEt3R among all settings, but
its CLIPdir score collapses to 0.047, indicating that over-
attending within local spatio-temporal neighborhoods can
oversmooth edits, weaken text alignment, and lead to tex-
ture repetition or view-dependent artifacts, as shown in Fig.
7 of the main paper. Similarly, configurations that only ac-
tivate STGA in deeper blocks (e.g., 39–59, All layers) nei-
ther recover the consistency of early-layer STGA nor pre-
serve high editing fidelity, suggesting that late-stage modifi-
cations are less effective for enforcing stable geometry and
motion.

Chosen configuration. Based on these observations, we
adopt the 0–29 configuration as our default choice in the
main paper. This vital layer range provides a balanced com-
promise: it substantially improves temporal and multi-view
consistency over the baseline and deep-only variants, while
incurring only a modest decrease in CLIPdir relative to the
no-STGA setting.
In practice, we find that this trade-off
yields visually smoother 4D reconstructions and more re-
liable 4D scene editing, whereas configurations with either
no STGA or overly deep STGA tend to produce flickering,
geometric drift, or oversmoothed, weakly edited results.

F. Additional Ablation Study

We conduct additional ablation study to evaluate the im-
pact of Asymmetric Sub-Grid Traversal (AGT) in Dynamic-
eDiTor.

4

2D Consistency

Reconstruction Fidelity

Editing Fidelity

STGA CTP

Local
Warp-Err 10−3

↓

Global
Warp-Err 10−3

↓

-
✓
-

✓

-
-
✓

✓

56.98
38.64
29.44

28.94

58.37
42.33
31.63

30.69

Local
MEt3R 10−1 ↓
1.0721
0.9277
1.0695

Global

MEt3R 10−1 ↓ PSNR ↑ SSIM ↑ LPIPS ↓ CLIPdir ↑ CLIPsim ↑
0.5414
0.6407
0.6418

0.1930
0.1872
0.1944

1.4312
1.2953
1.4364

0.1408
0.1122
0.1165

0.7445
0.7875
0.8013

26.14
28.08
28.74

0.9074

1.2657

29.25

0.8064

0.1006

0.1849

0.6397

Table 6. Ablation Study: Local and Global Consistency. Our method improves both local and global 2D consistency, ensuring that
each sub-grid remains coherent both internally (local) and with its neighbors (global). Each component, STGA and CTP, helps maintain
temporal and multi-view consistency, improving overall 4D reconstruction. By enforcing a globally stable 4D structure, our method
achieves more consistent spatio-temporal behavior and higher reconstruction fidelity. Although CLIP-based metrics [42] show a slight
drop due to the trade-off between semantic alignment and spatio-temporal coherence, our approach still delivers more stable and reliable
4D edits, avoiding the geometric and temporal artifacts seen in the ablated variants.

2D Consistency

Reconstruction Fidelity Editing Fidelity

CTP-Full CTP-Flow

Local
Warp-Err 10−3

↓

Global
Warp-Err 10−3

↓

-
-
✓

✓

-
✓
-

✓

56.98
29.79
33.22

28.94

58.37
32.66
37.36

30.69

Local
MEt3R 10−1 ↓
1.0721
0.9205
0.9094

Global

MEt3R 10−1 ↓ PSNR ↑ SSIM ↑ LPIPS ↓ CLIPdir ↑ CLIPsim ↑
0.6407
0.7445 0.1408
0.6402
0.7990 0.1034
0.6400
0.7906 0.1089

0.1930
0.1852
0.1865

1.4312
1.2813
1.2736

26.14
28.97
28.19

0.9074

1.2657

29.25

0.8064 0.1006

0.1849

0.6397

Table 7. Ablation Study: Context Token Propagation (CTP). This ablation study is conducted with STGA included to isolate the effect
of CTP. The results show that our method maintains both local (within each sub-grid) and global consistency. Full Token Inheritance (CTP-
Full) and Flow-Guided Token Replacement (CTP-Flow) play a crucial role in reinforcing temporal and multi-view coherence, enabling
more accurate reconstruction of edited dynamic scenes. Although CLIP-based metrics [42] show a slight trade-off, CTP significantly
enhances spatio-temporal consistency and overall 4D editing fidelity.

Asymmetric Sub-Grid Traversal (AGT) For the abla-
tion of AGT, we perform experiments without CTP, as it
relies on the sliding mechanism introduced by AGT. AGT
is designed to create overlapping regions between adjacent
sub-grids, promoting smoother transitions and improving
global consistency. We hypothesize that removing this over-
lap will yield results that remain locally consistent within
each sub-grid but exhibit severe temporal and multi-view
discontinuities across sub-grid boundaries.

To fairly assess global consistency, we introduce two
new metrics: Global Warping Error and Global MEt3R.
Unlike their standard versions, these metrics are computed
only between the left boundary frames of adjacent sub-
grids, directly quantifying the discontinuities that AGT
aims to mitigate. Additionally, we define per-frame consis-
tency metrics as Local Warping Error and Local MEt3R,
which are the original 2D consistency metric used in the
main paper.

As shown in Tab. 4, removing AGT yields slightly
higher local consistency because each sub-grid updates all
its frames during every iteration. However, without any
connection between sub-grids, clear discontinuities emerge
between them, degrading overall 4D reconstruction qual-
ity. In contrast, AGT introduces overlap across sub-grids,

enabling information to propagate between them and pro-
ducing more coherent results, despite a slight reduction
in local consistency, as only the non-overlapping frames
are updated. Overall, these findings confirm that AGT
plays a crucial role in preserving global coherence, enabling
higher-quality and more faithful 4D reconstruction than us-
ing STGA alone.

We also observe that

the non-sliding variant yields
slightly higher CLIP scores, reflecting the inherent trade-off
between consistency and text alignment. Without sliding,
the model can more aggressively edit each isolated sub-grid
to match the prompt, but this comes at the cost of failing to
produce a globally coherent 4D scene, which is the primary
objective of our method.

G. Monocular Video Setting

4D dynamic scene editing typically refers to a multi-view
video setting where sufficient spatio-temporal information
is captured. However,
to explore the applicability of
Dynamic-eDiTor in a monocular setting, we evaluate our
method on the DyCheck [13] dataset using Deformable 3D
Gaussian Splatting model [59]. Since a monocular dataset
contains only a single camera, we modify the camera–time
grid to a purely temporal grid:

5

Gridtemp = {ft | t ∈ [0, . . . , T ]},

(9)

Accordingly, each sub-grid St consists of consecutive

frames along the temporal axis:

St = {ft, ft+1, ft+2, ft+3}.

(10)

Based on this modified sub-grid, we apply same Spatio-
Temporal Sub-Grid Attention (STGA) mechanism. How-
ever, because only temporally adjacent frames are available,
the key and value sets KSt and VSt become:

KSt = [Kft, Kft+1, Kft+2, Kft+3],
VSt = [Vft, Vft+1, Vft+2, Vft+3].

Thus, STGA in the monocular setting becomes:

STGA(St) = softmax

(cid:16)

[Qtxt, RoPE(Qft)] ·
(cid:17)

(cid:112)

[Ktxt, RoPE(KSt)]⊤/

dk

· [Vtxt, VSt],

(11)

(12)

where dk denotes the dimensionality of the key vectors.

For Context Token Propagation (CTP), where the token
representation is defined as ϕ(St) = STGA(St), we em-
ploy two Context Token Propagation strategies: Full Token
Inheritance and Flow-guided Token Replacement. Since the
sub-grids overlap by two temporal frames, we directly re-
place the entire current token ϕ(Scurr) in these overlapped
frames with the previous token ϕ(Sprev). For the non-
overlapped region, which corresponds to the two rightmost
frames of the sub-grid, we apply flow-guided token replace-
ment. To propagate the most recent temporal information,
we warp tokens from the rightmost frame of the overlapped
region and replace the tokens of the two non-overlapping
frames:

ˆϕr(St) = Warp(cid:0)Ft→t−1(x, y), ϕr(St−1)(cid:1),

(13)
where ˆϕr(St) denotes the warped tokens in the rightmost
column of the patch and Ft→t−1(x, y) represents the down-
sampled forward flow. To ensure precise replacement, we
compute a validity mask M(x,y) and replace only tokens in
valid regions with warped tokens.

As illustrated in Fig. 8, Dynamic-eDiTor achieves sta-
ble and reliable monocular scene editing. Our model effec-
tively maintains the temporal consistency, and both STGA
and CTP contribute significantly to producing temporally
coherent non-rigid appearance edits and semantic local edit-
ing.

6

Figure 10. User Study. The user study results indicate a human
preference for Dynamic-eDiTor, with superior ratings in both con-
sistency and edited-quality categories compared to all baselines

Dynamic-eDiTor4D24DCtrl-DInstruct-4DGS01020304050607080Selection Percentage (%)Q1: Prompt Alignment***Dynamic-eDiTor4D24DCtrl-DInstruct-4DGS01020304050607080Selection Percentage (%)Q2: Temporal Consistency*Dynamic-eDiTor4D24DCtrl-DInstruct-4DGS01020304050607080Selection Percentage (%)Q3: Viewpoint Consistency***Dynamic-eDiTor4D24DCtrl-DInstruct-4DGS01020304050607080Selection Percentage (%)Q4: Motion consistency***Dynamic-eDiTor4D24DCtrl-DInstruct-4DGS01020304050607080Selection Percentage (%)Q5: Identity Preservation***Dynamic-eDiTor4D24DCtrl-DInstruct-4DGS01020304050607080Selection Percentage (%)Q6: Overall Quality***Figure 11. Qualitative Results. Dynamic-eDiTor enables higher-quality manipulation of non-rigid content and delivers more complete
edits across the 4D scene. The upper row contains the original rendered frames, while the rows beneath show the edited 4DGS results
from each baseline approach. Our method (bottom row) demonstrates superior correspondence to the text prompt and achieves strong edit
fidelity while maintaining temporal and spatial consistency.

7

“Change his cap into a yellow cap”“Make him control floating fire while cooking the steak”“Make the scene look like a volcano with glowing lava reflections”Instruct 4DGSCTRL-DOursInstruct 4D-to-4DSourceFigure 12. Qualitative Results. Dynamic-eDiTor preserves both multi-view and temporal consistency, enabling high-quality text-driven
editing of pre-trained 4D Gaussian Splatting. It is capable of performing effective edits across diverse scenes as well as on local objects.

Figure 13. User study interface and questionnaire. We illustrate the interface used in our user study. Each participant is first shown
the original scene and text prompt, then presented with four edited 4D-rendered video results (A–D) generated by different methods.
Participants watch the videos and select the best method for each of the six evaluation criteria: prompt alignment (Q1), temporal consistency
(Q2), viewpoint consistency (Q3), motion consistency (Q4), identity preservation (Q5), and overall quality (Q6).

8

“Make the kitchen scene appear as though it's underwater”“Change his apron to a yellow apron”Novel 4D Renderings from Pre-trained 4DGS“Transform the kitchen into vaporwave aesthetic with pink color”Novel 4D Renderings from Edited 4DGSSource 4D Scene “Coffee Martini”Source 4D Scene “Flame Steak”Source 4D Scene “Cut Roasted Beef”“Make the steak glow with a magical green light”Source 4D Scene “Sear Steak”