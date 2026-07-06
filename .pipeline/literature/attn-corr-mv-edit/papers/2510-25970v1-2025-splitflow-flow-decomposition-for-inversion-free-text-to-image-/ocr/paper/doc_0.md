5
2
0
2

t
c
O
9
2

]

V
C
.
s
c
[

1
v
0
7
9
5
2
.
0
1
5
2
:
v
i
X
r
a

SplitFlow: Flow Decomposition for Inversion-Free
Text-to-Image Editing

Sung-Hoon Yoon1*, Minghan Li1*, Gaspard Beaudouin2, Congcong Wen1,3,
Muhammad Rafay Azhar1, and Mengyu Wang1,4†
1Harvard AI and Robotics Lab, Harvard University
2École des Ponts, Institut Polytechnique de Paris 3New York University Abu Dhabi
4Kempner Institute for the Study of Natural and Artificial Intelligence, Harvard University
{syoon13,mli4}@meei.harvard.edu, gaspard.beaudouin@eleves.enpc.fr,
cwen2@meei.harvard.edu, rafayazhar@college.harvard.edu,
mengyu_wang@meei.harvard.edu

Abstract

Rectified flow models have become a de facto standard in image generation due to
their stable sampling trajectories and high-fidelity outputs. Despite their strong gen-
erative capabilities, they face critical limitations in image editing tasks: inaccurate
inversion processes for mapping real images back into the latent space, and gradient
entanglement issues during editing often result in outputs that do not faithfully
reflect the target prompt. Recent efforts have attempted to directly map source
and target distributions via ODE-based approaches without inversion; however,
these methods still yield suboptimal editing quality. In this work, we propose
a flow decomposition-and-aggregation framework built upon an inversion-free
formulation to address these limitations. Specifically, we semantically decompose
the target prompt into multiple sub-prompts, compute an independent flow for
each, and aggregate them to form a unified editing trajectory. While we empirically
observe that decomposing the original flow enhances diversity in the target space,
generating semantically aligned outputs still requires consistent guidance toward
the full target prompt. To this end, we design a projection and soft-aggregation
mechanism for flow, inspired by gradient conflict resolution in multi-task learn-
ing. This approach adaptively weights the sub-target velocity fields, suppressing
semantic redundancy while emphasizing distinct directions, thereby preserving
both diversity and consistency in the final edited output. Experimental results
demonstrate that our method outperforms existing zero-shot editing approaches in
terms of semantic fidelity and attribute disentanglement. The code is available at
https://github.com/Harvard-AI-and-Robotics-Lab/SplitFlow.

1

Introduction

Flow-based generative models have demonstrated superiority in synthesizing images and also in
text-to-image generation task. Building on these advances, recent research has actively explored
image editing methods that modify a given image to align with a target prompt. Due to the nature
of diffusion [20, 7, 23] and flow-based generative models [1, 13, 15] , which generate samples
from noise through iterative refinement, editing typically requires an inversion step to estimate
the corresponding noisy latent representation. However, this inversion process is often imperfect
and fails to recover an exact latent that reconstructs the original image. As a result, the editing
process may suffer from semantic drift, visual distortion, or inconsistent attribute manipulation. Even

* Equal contribution. † Corresponding author.

39th Conference on Neural Information Processing Systems (NeurIPS 2025).

 
 
 
 
 
 
when a precise inversion allows near-perfect reconstruction, an empirical trade-off arises between
reconstructability and editability. Latents that are highly optimized to match the input image tend to
be rigid and entangled, meaning that adjusting a single attribute often leads to unintended changes in
unrelated features [2].

Recently, some efforts have been made to improve the editing process based on rectified flow
models [19, 26, 3, 29, 31] and also inversion-free method that directly maps the source and target
distribution [11], but these methods show limited semantic fidelity due to gradient entanglement and
prompt-latent misalignment. In particular, when a complex target prompt contains multiple semantic
attributes (e.g., "a german shepard dog with black sunglasses jumping on the grass with mouth
opened"), a single editing trajectory guided by the full prompt often leads to entangled gradients and
conflicting directions in the semantic space. This makes it difficult to isolate and control the influence
of individual attributes, resulting in either under-edited or overly distorted outputs.

Motivated by these issues, we propose SplitFlow, which decomposes the flow induced by the target
prompt into independent sub-target flows derived from semantically decomposed sub-prompts. By
computing independent editing flows for each sub-prompt and aggregating them into a unified
trajectory while mitigating flow conflict, our method achieves improvements in both fidelity and
editability. Performance on the PIE-Bench benchmark [10] demonstrates that the proposed approach
outperforms prior methods.

The contributions of this paper are threefold:

• We demonstrate that decomposing the editing flow improves the fidelity of the edited image,

especially in preserving background consistency.

• We propose SplitFlow, which progressively approximates the target latent through flow

decomposition followed by flow aggregation.

• We introduce a projection-and-aggregation method that aligns sub-target flows with the
target direction, while preserving their semantic diversity and alleviating potential conflicts
velocity field that arise during integration.

2 Related Work

Diffusion and Rectified Flow. Diffusion models [21, 18] synthesize images by gradually reversing
a noising process that transforms data into Gaussian noise. Starting from random noise, they
iteratively denoise through learned score functions, generating high-quality outputs over many
timesteps. Rectified Flow (RF) [13, 15] introduces a more stable and efficient generation process via
a straight trajectory in latent space.

Text-to-Image Inversion and Editing. Text-guided image editing aims to modify a given image to
match a target text prompt. Most diffusion-based editing pipelines rely on first mapping the image
back into the model’s latent space, typically in the form of Gaussian noise. DDIM [21] enables
approximate inversion via a deterministic trajectory, but suffers from cumulative errors due to its
linear approximation. To improve inversion accuracy, optimization-based approaches [16, 25, 8]
have been proposed, though at a high computational cost. On the editing side, early methods achieve
localized edits by fine-tuning diffusion models [5, 12] or manipulating cross-attention maps [6, 24].
While effective, these methods still operate within the diffusion framework and depend heavily on
either inversion or fine-tuning, which are often inefficient for practical use.

Recent efforts have explored RF models for editing, which offer more stable and efficient sampling
trajectories than diffusion models. RF-Inversion [19] formulates editing as an optimal control problem
to balance editability and fidelity, RF-Solver [26] incorporates attention injection to guide editing,
and FireFlow [3] employs higher-order ODE solvers to improve inversion accuracy. Despite their
advantages, these methods still depend on iterative re-noising procedures, making them prone to
cumulative error. FTEdit [29] reduces errors by performing iterative average at each inversion
timestep, which is basically equivalent to increasing the number of sampling steps.

Inversion-Free Editing. Unlike traditional inversion-based approaches, which require recovering
the noise latent that originally generated the image, inversion-free methods bypass this step and
InfEdit [30] introduces an early inversion-free
directly optimize in the image or latent space.

2

framework based on the consistency models [22]. FlowEdit [11] extends this idea to RF models
by directly manipulating image-space velocity differences. However, it lacks directional selectivity
and often struggles with global edits. These works highlight that explicitly modeling semantic flow
differences enhances editing control and efficiency.

Multi-Task and Flow Decomposition. Our method builds upon insights from gradient conflict
resolution in multi-task learning [32, 17, 14], where conflicting objectives are resolved via adaptive
re-weighting. Similarly, we propose to semantically decompose the target prompt into multiple
sub-flows and adaptively aggregate them for consistent and diverse edits. To our knowledge, our
work is the first to incorporate flow decomposition and aggregation into text-based image editing
framework.

3 Preliminaries

3.1 Flow Matching and Rectified Flow

Let Rd denote the data space, and let x0 ∈ Rd be an initial data point sampled from a source
distribution p0. Flow Matching (FM) methods [15, 13, 1] aim to learn a time-dependent vector field
vθ(xt, t) : [0, 1] × Rd → Rd, such that the solution to the following ODE transports x0 ∼ p0 to
x1 ∼ p1, where p1 denotes the target distribution:

dxt = vθ(xt, t)dt

(1)

The solution xt describes a continuous trajectory defined by the ODE, starting from the initial point
x0 and reaching the target point x1. The ground-truth vector field v∗(xt, t) governs this trajectory
and induces a distributional path xt that satisfies the boundary conditions xt=0 = x0 and xt=1 = x1.
The objective of FM is to learn a parameterized vector field vθ(xt, t) that approximates v∗(xt, t) by
minimizing the following regression loss:

L(θ) = Ext,t[∥vθ(xt, t) − v∗(xt, t)∥2
2],

(2)

where || · ||2
2 denotes mean square error. Here, FM enables deterministic sampling via ODEs, avoiding
the stochastic noise accumulation seen in diffusion models. By leveraging known couplings between
distributions, it ensures both interpretability and fidelity. This leads to faster, more stable sampling and
a principled connection to optimal transport, making FM a strong candidate for generative modeling.
Rectified Flow (RF) [15], a special case of FM, aims to learn an ODE whose solution closely follows
straight-line trajectories between pairs of points sampled from x0 and x1. The ground-truth vector
field is defined as v∗(xt, t) = x1 − x0, where xt is the linear interpolation between x0 and x1. The
training objective can thus be formulated as:

L(θ) = Ext,t ∥vθ(xt, t) − (x1 − x0)∥2

2 , where xt = (1 − t)x0 + tx1.

(3)

By eliminating the need for stochastic sampling and instead following deterministic linear paths,
RF enables faster and more stable performance in downstream tasks such as ODE-based generative
modeling and image editing.

3.2

Inversion-free Image Editing

0 , guided by a source text prompt φsrc, into an
Image editing aims to transform a source image xsrc
edited image xtgt
0 using a target text prompt φtgt. In RF, the trajectory between noise and image
is assumed to be linear, meaning that the noisy latent at any timestep can be obtained via linear
interpolation. Leveraging this property, inversion-free image editing method [11] bypass the need
for latent inversion by estimating the vector field difference between the source and target images at
each timestep. This enables the construction of a transition path in the clean image space, gradually
mapping the source image toward the target. Specifically, the target-aligned latent at timestep t,
denoted as xFE

, can be approximated by:

t

t = xsrc
xFE
The evolution of this trajectory follows the ODE:
t = v∆

θ (xtgt

, xsrc
t

dxFE

) dt ≈ v∆

t

0 + xtgt

t − xsrc

t

.

θ (xFE

t−1 + xsrc

t − xsrc

0 , xsrc

t

(4)

(5)

) dt,

3

Figure 1: Simplified visual illustration of the proposed SplitFlow. Purple, Blue, Orange line indicates
independent sub-target flow. The aggregation is done on a certain timestep. After the aggregation, we
use a single, unified flow. The notation in this figure follows the paper.

t

, xsrc
t

) = vθ(xtgt

where the difference in velocity fields guided by the source and target prompts is defined as:
t (xtgt
v∆
can be
directly obtained by linearly interpolating between it and a randomly sampled noise. In contrast, the
target image is unknown and cannot be directly interpolated. Therefore, xtgt
is approximated using
t−1 and Eq. (4) as follows: xtgt
the previous timestep xFE
t − xsrc
0 .

, t, φsrc). Since the source image is known, xsrc

, t, φtgt) − vθ(xsrc

t−1 + xsrc

t ≈ xFE

t

t

t

t

Based on the estimated velocity field difference, the entire editing process can be implemented as an
iterative trajectory in the clean image space. Starting from the source image, we initialize the path
with xFE
0 = xsrc
0 . At each timestep t, the edited latent is updated using the approximated velocity
θ (xtgt
difference: xFE
t−1 = xFE
). This iterative procedure continues until the trajectory
converges to the desired target image.

t + ∆tv∆

, xsrc
t

t

4 Method

Long target prompts often contain multiple attributes and complex semantics, resulting in a large
semantic gap between the source and target in the latent space. This gap makes direct editing
challenging, as entangled gradients can degrade edit quality. Providing simultaneous guidance for all
attributes may lead to conflicting flows, which can cause semantic drift or even failure in the editing
process. To address this challenge, we propose SplitFlow, an editing framework that progressively
approximates the target latent through flow decomposition (Sec. 4.1) followed by flow composition
(Sec. 4.2). Specifically, we first decompose the semantic complexity of the target prompt into a set of
sub-target prompts and compute an independent flow for each, enabling latent directional components
to be isolated and manipulated separately. These sub-flows are then aggregated into a unified flow
that semantically aligns with the original target prompt. The editing process proceeds along this
unified trajectory, resulting in more stable, diverse edits.

4.1 Progressive Target Approximation with Flow Decomposition

In image editing tasks, the semantic gap between a source prompt φsrc and a target prompt φtgt
is often complex and high-dimensional. Direct transformation from source to target may lead to
unstable or imprecise editing results. To address this, we propose to decompose the overall semantic
transition into a sequence of intermediate sub-target prompts {φtgt(i)}N
i=1, where N is the number of
sub-target prompts. This decomposition simplifies the editing task into semantically controllable and
progressively guided transformations.

To perform the decomposition, we leverage a Large Language Model (LLM) as a prompt reasoning
engine, represented as a function fLLM. We construct a composite input sequence by concatenating
an instruction prompt ψ, the source prompt φsrc, and the target prompt φtgt. Then we feed the input

4

Composition(Sec. 4.2)Targetcaption:A germanshepharddog [with black sunglasses] [jumping] on the grass with mouth [opened]Sourcecaption: A germanshepharddog stands on the grass with mouth [closed]A germansheparddog with black sunglassA black sunglasses dog jumps grassA dog with open mouth jump grassLLM (     or etc)“Write semantic captions that split the target caption.”Decomposition(Sec. 4.1)to fLLM to generate a sequence of sub-target prompts that represent incremental semantic transitions:

{φtgt(i)}N

i=1 = fLLM(Φ), Φ = concat[ψ, φsrc, φtgt].

(6)

Each sub-target prompt φtgt(i) captures a localized semantic component that contributes to the overall
transformation from φsrc to φtgt. For example, as shown in Fig. 1, given a source prompt φsrc = “A
german shepherd dog stands on the grass with mouth closed” and a target prompt φtgt = “A german
shepherd dog with black sunglasses jumping on the grass with mouth opened”, and instruction prompt
ψ = “Write semantic captions that split the target caption.”, the resulting sub-target prompts may
be: {φtgt(i)}N
i=1 = { “A black sunglasses dog jumps grass”, “A dog with open mouth jump grass”,
“A german shepherd with black sunglasses” }. The number of sub-target prompts N is adaptively
determined by fLLM based on the degree and complexity of the semantic difference. In most cases,
N ≤ 3, which yields a compact yet effective semantic trajectory for guided editing.

Following the formulation of the baseline (Eq. (4)–(5)), we extend the framework to handle each
sub-target prompt individually. For each sub-target prompt φtgt(i), we define a corresponding flow
xFE(i)
governed by an independent velocity field. Specifically, the sub-target flow is expressed as
t
follows:

xFE(i)
t
denotes the initial latent of the source image, xsrc

− xsrc
(7)
t
where xsrc
is the interpolated latents at timestep t
between the source image and a Gaussian noise. Accordingly, the ODE governing each decomposed
sub-target flow is given by the sub-target relative velocity field v∆

0 + xtgt(i)

= xsrc

0

,

t

t

t (xtgt(i)
v∆

t

, xsrc
t

) = vθ(xtgt(i)

t

t (xtgt(i)

):

, xsrc
t
t
, t, φtgt(i)) − vθ(xsrc

t

, t, φsrc).

is not directly observable during inference, we approximate it based on the previously
t − xsrc
0 . The decomposition phase starts from

t−1 + xsrc

≈ xFE(i)

t

t

) · dt,

= v∆

, xsrc
t

t (xtgt(i)

dxFE(i)
t
Since xtgt(i)
updated latent in Eq. (7) as: xtgt(i)
ηmax and proceeds until ηdec.

t

4.2 Flow Composition

While decomposing the flow, as described in Sec. 4.1, allows us to disentangle the gradients and
achieve independent transformations, the ultimate objective in the image editing task is to perform
editing aligned with the target prompt faithfully. Therefore, we devise a method to compose the
previously generated sub-target flows into a unified flow that adheres to the full semantics of the
target prompt. Considering the formulation of the ODE as shown in Eq. 1, the velocity field computed
for each sub-target prompt can be interpreted as a gradient-like vector in latent space that guides
the latent representation toward the target state. In multi-task learning (MTL), it is well known that
gradients from different tasks can conflict, leading to unstable optimization or degraded performance
on each tasks. To address this issue, various strategies such as gradient projection and orthogonality
constraints have been proposed. Inspired by gradient conflict resolution methods [17, 14] in MTL,
we propose a method that mitigates interference between sub-target velocity fields while effectively
achieving the desired image editing objectives.

4.2.1 Latent Trajectory Projection (LTP).

To enforce global semantic consistency with the target flow while maintaining the diversity of each sub-
target flow, we project each sub-target latent (conditioned on φtgt(i)) onto the target latent (conditioned
on φtgt): xFE
t ∥2.
Here, the projection of each sub-target latent {xFE(i)

. To perform this projection, we normalize the target latent as ˆxFE

is computed as follows:

t = xFE

t /∥xFE

t

xproj(i)
t

=

(cid:16)

t
⟨xFE(i)
t

i=1 onto ˆxFE
}N
(cid:17)

t

, ˆxFE
t

⟩

ˆxFE
t

,

(8)

where the inner product (⟨·, ·⟩) is computed along the channel dimension of the latent. By projecting
the sub-target latent onto the target latent, we ensure that the overall editing process remains consistent
with the intended semantic shift. We then aggregate the projected sub-target latent to form the
projected latent:

xproj
t =

1
N

N
(cid:88)

i=1

xproj(i)
t

.

5

(9)

t

and the projected sub-target latents {xproj(i)

While both the target latent xtgt
}N
i=1 are aligned along
the same semantic direction, their origins differ fundamentally: the former stems from a unified
trajectory conditioned on the full target prompt, whereas the latter are partial trajectories derived
from sub-prompts and aligned through projection. This approach retains the global coherence of the
target trajectory while preserving localized variations introduced by sub-target prompts, enhancing
both semantic consistency and editing diversity.

t

4.2.2 Velocity Field Aggregation (VFA).

After projection, to further enhance flow diversity, we introduce Velocity Field Aggregation (VFA),
which combines the velocity fields of sub-target flows. To quantify the directional consistency among
sub-target flows, we compute the cosine similarity between their relative velocity fields with respect
to the source latent. Specifically, we first compute the relative velocity vector between xproj(i)
and
xsrc
t

as follows:

t

gi

:= v∆

t (xproj(i)

t

, xsrc
t

) = vθ(xproj(i)

t

, t, φtgt(i)) − vθ(xsrc

t

, t, φsrc)

The cosine similarity Sij between the i-th and j-th sub-target prompt is defined as:

Sij =

(cid:68)

ˆv∆(i)
t

, ˆv∆(j)
t

(cid:69)

,

ˆv∆(i)
t

=

t (xproj(i)
v∆
t (xproj(i)
∥v∆

t

t

, xsrc
t
, xsrc
t

)

)∥

.

(10)

(11)

t

is the normalized from v∆

Here, ˆv∆(i)
, xsrc
) to compute cosine similarity. This metric cap-
t
tures the angular agreement between projected velocity directions, thereby reflecting the consistency
of semantic changes introduced by each sub-target prompt. By applying the softmax operation to the
cosine similarity map S ∈ RN ×N ×H×W , we obtain a weight map w ∈ RN ×H×W that determines
the relative contribution of each velocity field at every spatial location (h, w) in the latent grid:

t (xproj(i)

t

¯v∆
t (h, w) =

N
(cid:88)

i=1

wi(h, w) · v∆(i)

t

(h, w), wi(h, w) =

exp

(cid:16)(cid:80)

j̸=i Sij(h, w)

(cid:17)

(cid:80)

k exp

(cid:16)(cid:80)

j̸=k Skj(h, w)

(cid:17) .

(12)

Combining the projected latent from Eq. (9) with the aggregated velocity field ¯v∆
aggregation can be updated as follows:

θ , the latent after

t ← xproj
xFE

t + ¯v∆
t

· dt.

(13)

Since the proposed VFA adaptively weights the sub-target velocity fields based on their semantic
alignment, it not only suppresses the influence of redundant flows but also emphasizes those with
distinct semantic directions. This enables the model to preserve editing diversity while maintaining
coherent alignment with the target prompt. Also, note that the LTP and VFA are applied at the end of
the decomposition phase (ηdec).

Mathematical Justification of VFA. Here, we mathematically verify why VFA improves both
fidelity and editability over mere averaging by showing:

⟨¯g, gavg⟩ ≥ ||gavg||2,

(14)

(cid:80)K

i=1 wi gi and gavg = 1
K

i=1 gi. Here, Skj is denoted as ⟨ˆgk, ˆgj⟩ and ak = (cid:80)
(cid:80)K
i=1 ai . Thus, the proposition is equivalent to proving (cid:80)

where ¯g = (cid:80)K
j Skj.
We first reformulate Eq. (14) in terms of the scores ai, where the LHS is ⟨¯g, gavg⟩ = 1
i=1 wiai
K
and the RHS is ∥gavg∥2 = 1
i wiai ≥
K2
1
i ai. The proof combines two standard results. First, from Gibbs’ inequality, the KL-divergence
K
between the softmax distribution w = {wi} and the uniform distribution u = {1/K} is non-negative,
which implies: (cid:80)K
i eai. Second, applying Jensen’s
inequality to the convex function f (x) = ex gives log(E[ea]) ≥ E[a], which in our context is:

i=1 wiai ≥ log(Z/K) (14-1), where Z = (cid:80)

(cid:80)K

(cid:80)

log(Z/K) = log

(cid:32)

1
K

K
(cid:88)

i=1

(cid:33)

eai

≥

1
K

K
(cid:88)

i=1

ai

(14-2)

6

Table 1: Quantitative comparison results on PIE benchmark. For each model group (diffusion-based
and flow-based), the best and second-best values are indicated in bold and underlined, respectively.
Ours† is the result with a fidelity-enhanced setting.

Method

Model

DDIM [21]
DDIM [21]
Null-text [16]
PnP-Inv [10]
PnP-Inv [10]

RF-Inversion [19]
RF-Solver [26]
FireFlow [3]
Flow Edit [11]
FTEdit [29]
iRFDS [31]
FlowEdit [11]
FlowEdit [11]
SplitFlow(Ours)
SplitFlow(Ours)†
SplitFlow(Ours)

Diffusion
Diffusion
Diffusion
Diffusion
Diffusion

Flux
Flux
Flux
Flux
SD3.5
SD3
SD3
SD3.5
SD3
SD3
SD3.5

Structure

Background Preservation

CLIP Similarity

Editing

P2P
PnP
P2P
P2P
PnP

-
RF-Solver
RF-Solver
-
AdaLN
-
-
-
-
-
-

Distance ×103 ↓
69.4
28.22
13.44
11.65
24.29

40.6
31.1
28.3
27.7
18.17
62.72
27.24
11.80
25.96
14.55
11.68

PSNR ↑

LPIPS ×103 ↓ MSE ×104 ↓

SSIM×102 ↑ Whole ↑

Edited ↑

17.87
22.28
27.03
27.22
22.46

20.82
22.90
23.28
21.91
26.62
19.61
22.13
26.97
22.45
25.22
27.12

208.80
113.46
60.67
54.55
106.06

184.8
135.81
120.82
111.70
80.55
186.39
105.46
53.68
102.14
68.53
52.93

219.88
83.64
35.86
32.86
80.45

129.1
80.11
70.39
94.0
40.24
179.76
87.34
31.23
81.99
44.96
30.61

71.14
79.05
84.11
84.76
79.68

71.92
81.90
82.82
83.39
91.50
74.59
83.48
89.70
83.91
87.54
89.76

25.01
25.41
24.75
25.02
25.41

25.20
26.00
25.98
25.61
25.74
24.54
26.83
26.18
26.96
26.23
26.29

22.44
22.55
21.86
22.10
22.62

22.11
22.88
22.94
22.70
22.27
21.67
23.67
22.88
23.83
23.01
22.89

Chaining inequalities Eq. (14-1) and Eq. (14-2) directly yields the required result:

K
(cid:88)

i=1

wiai ≥ log(Z/K) ≥

1
K

K
(cid:88)

i=1

ai

This proof formalises why VFA improves both fidelity and editability: It suppresses conflicts, steering
the update toward high-consensus attributes. Empirically, this manifests as higher background
preservation and better CLIP similarity in Table 1-2.

When the decomposition phase is ended, the aggregated latent now follows the ODE formulation
of the target prompt as described in Sec. 3.2. The decomposed flow stages facilitate fine-grained
attribute manipulation without gradient entanglement, while the final unified flow phase ensures
alignment with the holistic editing intent. This hybrid strategy improves editing stability and fidelity
by integrating diversity-aware adjustments with prompt-level consistency. A detailed algorithmic
description of SplitFlow is included in the supplementary material.

5 Experiments

5.1 Experimental Setup

Implementation Details. To show the effectiveness of the proposed method and for a fair com-
parison with the prior works, we employed the commonly used Stable Diffusion (SD3, SD3.5) [4]
rectified flow model. By following the protocol of the baseline [11], we use the same T = 50 steps
with ηmax = 33, which skips the first one-third steps. The CFG values for the source and target
are set to 3.5 and 13.5, respectively. The decomposition ηdec is set to 28, which lasts for 5 steps
(ηmax − ηdec). To decompose the target prompt, we used Mistral-7B [9].

Dataset. We evaluate our method on Prompt-based Image Editing (PIE) Benchmark [10], which
contains 700 images of natural and artificial scenes. In PIE benchmark, ten categories span from
random editing written by volunteers to change image style. Each image includes a source prompt,
target prompt, editing directive, edit subjects, and editing mask.

Baselines and Evaluation Metrics. As this work focuses on image editing based on rectified
flow, we compare with the State-of-The-Art (SoTA) editing methods; RF-Inversion [19], RF-
Solver [26], FireFlow [3], iRFDS [31], FTEdit [29], and FlowEdit [11]. Diffusion-based models such
as DDIM [21, 16, 10] are also included for comparison. We evaluate our method on the PIE-Bench
dataset using standard metrics. For assessing reconstruction quality and background preservation, we
report image-level metrics: LPIPS [33], SSIM [27], MSE, PSNR, and Structure Distance [10]. To
measure semantic alignment with the target prompt, we use CLIP similarity [28].

7

Table 2: Ablation study on PIE-benchmark. Here AVG denotes the case where mere average is applied
for latent trajectory aggregation.

Baseline LTP VFA

✓
AVG
✓
✓

✓
✓

✓

Structure

Distance ×103 ↓
27.24
22.28
26.22
25.96

Background Preservation

CLIP Similarity

PSNR ↑

LPIPS ×103 ↓ MSE ×104 ↓

SSIM×102 ↑ Whole ↑

Edited ↑

22.13
23.36
22.37
22.45

105.46
92.00
103.58
102.14

87.34
68.26
83.67
81.99

83.48
85.00
83.76
83.91

26.83
26.81
26.93
26.96

23.67
23.67
23.82
23.83

Figure 2: Qualitative comparison of prompt-based image editing methods. Each row corresponds to a
specific editing instruction, where the source prompt is modified into a target prompt. From top to
bottom, the tasks are: (a) change “plant” to “flower”, (b) change “dumpling” to “sushi”, (c) change
"red and white" to "blue and green", (d) add "with hat", (e) delete "a single pink lotus flower is
growing in the middle of". The columns show the input image and the results generated by different
models, including Directinv+P2P, RFsolver, FireFlow, FlowEdit-Flux, FlowEdit-SD3, and SplitFlow.

5.2 Main Results

Comparison with State-of-the-art Methods. To demonstrate the effectiveness of the proposed
SplitFlow, we conducted experiments as shown in Table 1. Compared to the FlowEdit [11] and
iRFDS [31], within the same SD3 model, the proposed SplitFlow not only outperforms in preserving
background but also in editing quality. To further demonstrate the effect of the trade-off between
fidelity and editability, we omit the noise interpolation during the decomposition phase and directly
use the source latent xsrc
to better preserve structural details of the input image in the fidelity-
enhanced setting†. Compared to the state-of-the-art method FTEdit [29], our SplitFlow† (a fidelity-
enhanced variant) achieves superior performance in both Structure Distance and LPIPS, despite
FTEdit employing a stronger backbone model. Moreover, it significantly outperforms FTEdit in both
CLIP Similarity metrics, demonstrating better alignment with the target prompt. Also, compared

0

8

InputDirectinv+P2PFireFlowFlowEdit-FluxFlowEdit-SD3RFsolverSplitFlow-SD3a)Change“plant”to“flower”b)Change“dumplings”to“sushi”c)Change“red and white”to“blue and green”d)Add“with hat”e)Delete“a single pink lotus flower is growing in the middle of ”Table 3: Ablation study of aggregation step ηdec on PIE-benchmark.

ηdec

Baseline

Structure

Distance ×103 ↓
27.24

30
29
28
27
26

25.99
26.13
25.96
25.96
25.94

Background Preservation

CLIP Similarity

PSNR ↑

LPIPS ×103 ↓ MSE ×104 ↓

SSIM×102 ↑ Whole ↑

Edited ↑

22.13

22.41
22.41
22.45
22.44
22.44

105.46

102.33
102.26
102.14
102.39
102.70

87.34

83.06
82.66
81.99
82.15
82.27

83.48

83.88
83.85
83.91
83.91
83.91

26.83

26.92
26.90
26.96
26.92
26.95

23.67

23.79
23.71
23.83
23.85
23.84

Figure 3: Qualitative comparison results with more complex prompts.

to the methods based on Flux such as RF-Inversion [19], RF-Solver [26], FireFlow [3], SplitFlow†
outperforms the prior works. Within the SD3.5 model, SplitFlow demonstrates superior background
preservation capability compared to prior works.

Qualitative Comparison. The qualitative comparison results are presented in Fig. 2. Across various
scenarios—including change, add, and delete object prompts—our proposed SplitFlow demonstrates
superior editability while effectively preserving the background. For instance, as shown in Fig. 2-(d),
which involves adding “with hat” to a portrait of Mozart, other methods fail to generate the hat or
distort the original image, whereas our method successfully synthesizes the hat while maintaining the
integrity of the source image. Although it is well known that enhancing editability often compromises
fidelity, our approach achieves a favorable balance by disentangling gradients within the flow during
the editing process with decomposition. In Fig. 3, to further demonstrate the effectiveness of our
method, we provide qualitative comparison results with more complex scenario. In the first row,
given the source prompt “Three giraffes walk in a line through a lush, zoo-like forest path, while
another animal rests near a pond,” the editing prompt requires changing the three giraffes to elephants
and the other animal to a tiger. While FlowEdit fails to convert “three giraffes” to “three elephants,”
our method successfully performs the transformation and better preserves the semantic detail of “in
a line.” Additional qualitative results under complex scenarios are provided in the supplementary
material.

5.3 Detailed Analysis

Component Analysis. To validate the effect of the designed component, we conducted an ablation
study on PIE-benchmark as shown in Table 2. The result of simply averaging the individual flows
after decomposition is reported in the second column of Table 2, denoted as AVG. Interestingly,
even naive averaging of sub-flows maintains CLIP similarity on par with the baseline [11], while
significantly improving background preservation, as reflected in metrics such as PSNR, LPIPS,
MSE, and SSIM. We attribute this to the semantic decoupling effect of sub-flows, which localize
edits to specific attributes and reduce unintended changes in irrelevant regions. While semantic
decomposition and flow separation are key contributions of our work, our overarching objective
extends beyond fidelity enhancement. Our goal is to strike a balance between fidelity and editability,
ensuring that complex, multi-attribute prompts are both faithfully represented and accurately reflected
in the edited outputs. To this end, our proposed components—Latent Trajectory Projection (LTP) and
Velocity Field Aggregation (VFA)—go beyond averaging by explicitly aligning sub-flows with the
global editing direction and adaptively weighting their contributions. By applying LTP to align each

9

sub-flow with the target flow, we observe meaningful improvements in CLIP similarity, particularly
in the Edited metric, which is computed over the foreground mask. Although LTP results in lower
background preservation compared to simple averaging, it still outperforms the baseline in all
metrics. Furthermore, when VFA is applied, each sub-flow contributes more effectively to the final
trajectory. This not only enhances background preservation—similar to the averaging strategy—but
also improves CLIP similarity by promoting global semantic alignment while preserving diversity
across sub-prompts.

Ablation Study on Aggregation Timestep.
In Table 3, we conduct an ablation study on the
aggregation timestep ηdec to evaluate the effectiveness and robustness of SplitFlow. Across all tested
configurations, SplitFlow consistently outperforms the baseline. As ηdec decreases—corresponding
to a longer decomposition period—we observe improved editability at the expense of background
preservation. Considering this trade-off, we set ηdec = 28 for our final configuration. Compared to
the baseline, the total number of steps required by SplitFlow can be calculated as N ×(ηmax − ηdec) +
ηmax. Since N ≤ 3 in most cases, the inference steps can be approximated as 3×(33−28)+33 = 48.
In practice, FlowEdit requires 57 minutes for inference, whereas SplitFlow takes 83 minutes to
process 700 images on the PIE Benchmark. Additionally, prompt decomposition using an LLM takes
approximately 20 minutes. Additional detailed ablation studies on LLM, cost analysis are provided
in the supplementary material.

Limitations A potential limitation of our method lies in its dependence on the decomposition of the
target prompt. Since the editing flows are derived from sub-prompts, the quality and characteristics
of the final output can vary depending on the choice of LLMs. Although SplitFlow incurs a higher
inference time than the baseline, we emphasize that the LLM serves only as a proxy to facilitate our
main contribution—demonstrating that decomposing the editing process into sub-target flows can
significantly improve image-editing performance—and proposing a principled method to aggregate
these flows effectively. By showing that flow decomposition substantially enhances both fidelity
and editability in image editing, this work also opens up new directions for future research. These
include developing more effective prompt decomposition techniques using LLMs or vision-language
models, as well as exploring optimization-based approaches to mitigate gradient conflicts during
flow composition. Additional discussions, including analyses of extreme cases, are provided in the
supplementary materials.

6 Conclusion

In this paper, we proposed SplitFlow, a flow decomposition and composition framework designed to
address gradient entanglement and semantic conflict that arise in image editing with complex and
multi-attribute target prompts. SplitFlow computes independent editing flows for each sub-target
prompt and forms a unified trajectory through projection and aggregation, thereby maintaining
semantic alignment while mitigating interference between attributes. To this end, we introduced two
aggregation strategies: Latent Trajectory Projection (LTP), which aligns the directional components
of the latent trajectory to ensure coherence with the global target semantics, and Velocity Field
Aggregation (VFA), which adaptively integrates sub-target flows while preserving their semantic
diversity. These components enable SplitFlow to effectively balance fidelity and editability—two
often conflicting objectives in image editing. Extensive experiments on the PIE-Bench benchmark
demonstrate that our method consistently outperforms existing approaches in both visual quality
and prompt alignment. Our results confirm that decomposing the editing process into semantically
meaningful flows and carefully reassembling them provides a promising direction for accurate, and
high-quality text-guided image editing.

References

[1] Michael S. Albergo and Eric Vanden-Eijnden. Building Normalizing Flows with Stochastic

Interpolants, March 2023. arXiv:2209.15571 [cs].

[2] Yusuf Dalva, Kavana Venkatesh, and Pinar Yanardag. Fluxspace: Disentangled semantic editing
in rectified flow models. In 2025 IEEE/CVF Conference on Computer Vision and Pattern
Recognition (CVPR), pages 13083–13092, 2025.

10

[3] Yingying Deng, Xiangyu He, Changwang Mei, Peisong Wang, and Fan Tang. FireFlow: Fast
Inversion of Rectified Flow for Image Semantic Editing, December 2024. arXiv:2412.07517
[cs].

[4] Patrick Esser, Sumith Kulal, Andreas Blattmann, Rahim Entezari, Jonas Müller, Harry Saini,
Yam Levi, Dominik Lorenz, Axel Sauer, Frederic Boesel, et al. Scaling rectified flow trans-
formers for high-resolution image synthesis. In Forty-first international conference on machine
learning, 2024.

[5] Rinon Gal, Yuval Alaluf, Yuval Atzmon, Or Patashnik, Amit H Bermano, Gal Chechik, and
Daniel Cohen-Or. An image is worth one word: Personalizing text-to-image generation using
textual inversion. arXiv preprint arXiv:2208.01618, 2022.

[6] Amir Hertz, Ron Mokady, Jay Tenenbaum, Kfir Aberman, Yael Pritch, and Daniel Cohen-Or.
Prompt-to-Prompt Image Editing with Cross Attention Control, August 2022. arXiv:2208.01626
[cs].

[7] Jonathan Ho, Ajay Jain, and Pieter Abbeel. Denoising diffusion probabilistic models. Advances

in neural information processing systems, 33:6840–6851, 2020.

[8] Vincent Tao Hu, David W. Zhang, Pascal Mettes, Meng Tang, Deli Zhao, and Cees G. M. Snoek.
Latent Space Editing in Transformer-Based Flow Matching, December 2023. arXiv:2312.10825
[cs].

[9] Albert Q. Jiang, Alexandre Sablayrolles, Arthur Mensch, Chris Bamford, Devendra Singh
Chaplot, Diego de las Casas, Florian Bressand, Gianna Lengyel, Guillaume Lample, Lucile
Saulnier, Lélio Renard Lavaud, Marie-Anne Lachaux, Pierre Stock, Teven Le Scao, Thibaut
Lavril, Thomas Wang, Timothée Lacroix, and William El Sayed. Mistral 7b, 2023.

[10] Xuan Ju, Ailing Zeng, Yuxuan Bian, Shaoteng Liu, and Qiang Xu. Direct Inversion: Boosting

Diffusion-based Editing with 3 Lines of Code, October 2023. arXiv:2310.01506 [cs].

[11] Vladimir Kulikov, Matan Kleiner, Inbar Huberman-Spiegelglas, and Tomer Michaeli.
FlowEdit: Inversion-Free Text-Based Editing Using Pre-Trained Flow Models, December
2024. arXiv:2412.08629 [cs].

[12] Nupur Kumari, Bingliang Zhang, Richard Zhang, Eli Shechtman, and Jun-Yan Zhu. Multi-
concept customization of text-to-image diffusion. In Proceedings of the IEEE/CVF conference
on computer vision and pattern recognition, pages 1931–1941, 2023.

[13] Yaron Lipman, Ricky TQ Chen, Heli Ben-Hamu, Maximilian Nickel, and Matthew Le. Flow
matching for generative modeling. In The Eleventh International Conference on Learning
Representations, 2023.

[14] Bo Liu, Xingchao Liu, Xiaojie Jin, Peter Stone, and Qiang Liu. Conflict-averse gradient descent
for multi-task learning. Advances in Neural Information Processing Systems, 34:18878–18890,
2021.

[15] Xingchao Liu, Chengyue Gong, et al. Flow straight and fast: Learning to generate and transfer
data with rectified flow. In The Eleventh International Conference on Learning Representations,
2023.

[16] Ron Mokady, Amir Hertz, Kfir Aberman, Yael Pritch, and Daniel Cohen-Or. Null-text Inversion
for Editing Real Images using Guided Diffusion Models, November 2022. arXiv:2211.09794
[cs].

[17] Aviv Navon, Aviv Shamsian, Idan Achituve, Haggai Maron, Kenji Kawaguchi, Gal Chechik,
and Ethan Fetaya. Multi-task learning as a bargaining game. arXiv preprint arXiv:2202.01017,
2022.

[18] Robin Rombach, Andreas Blattmann, Dominik Lorenz, Patrick Esser, and Björn Ommer. High-
resolution image synthesis with latent diffusion models. In Proceedings of the IEEE/CVF
conference on computer vision and pattern recognition, pages 10684–10695, 2022.

11

[19] Litu Rout, Yujia Chen, Nataniel Ruiz, Constantine Caramanis, Sanjay Shakkottai, and Wen-
Sheng Chu. Semantic Image Inversion and Editing using Rectified Stochastic Differential
Equations, October 2024. arXiv:2410.10792 [cs].

[20] Jascha Sohl-Dickstein, Eric Weiss, Niru Maheswaranathan, and Surya Ganguli. Deep unsuper-
vised learning using nonequilibrium thermodynamics. In International conference on machine
learning, pages 2256–2265. pmlr, 2015.

[21] Jiaming Song, Chenlin Meng, and Stefano Ermon. Denoising diffusion implicit models. In

International Conference on Learning Representations, 2021.

[22] Yang Song, Prafulla Dhariwal, Mark Chen, and Ilya Sutskever. Consistency models. 2023.

[23] Yang Song, Jascha Sohl-Dickstein, Diederik P Kingma, Abhishek Kumar, Stefano Ermon, and
Ben Poole. Score-based generative modeling through stochastic differential equations. arXiv
preprint arXiv:2011.13456, 2020.

[24] Narek Tumanyan, Michal Geyer, Shai Bagon, and Tali Dekel. Plug-and-play diffusion features
for text-driven image-to-image translation. In Proceedings of the IEEE/CVF Conference on
Computer Vision and Pattern Recognition, pages 1921–1930, 2023.

[25] Bram Wallace, Akash Gokul, and Nikhil Naik. Edict: Exact diffusion inversion via coupled
transformations. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern
Recognition, pages 22532–22541, 2023.

[26] Jiangshan Wang, Junfu Pu, Zhongang Qi, Jiayi Guo, Yue Ma, Nisha Huang, Yuxin Chen, Xiu

Li, and Ying Shan. Taming Rectified Flow for Inversion and Editing.

[27] Z. Wang, A.C. Bovik, H.R. Sheikh, and E.P. Simoncelli. Image quality assessment: From error
visibility to structural similarity. IEEE Transactions on Image Processing, page 600–612, Apr
2004.

[28] Chengdong Wu, Ling-Qiao Huang, Qianxi Zhang, Binyang Li, Lei Ji, Fan Yang, Guillermo
Sapiro, and Nan Duan. Godiva: Generating open-domain videos from natural descriptions. Apr
2021.

[29] Pengcheng Xu, Boyuan Jiang, Xiaobin Hu, Donghao Luo, Qingdong He, Jiangning Zhang,
Chengjie Wang, Yunsheng Wu, Charles Ling, and Boyu Wang. Unveil Inversion and Invariance
in Flow Transformer for Versatile Image Editing, March 2025. arXiv:2411.15843 [cs].

[30] Sihan Xu, Yidong Huang, Jiayi Pan, Ziqiao Ma, and Joyce Chai. Inversion-Free Image Editing

with Natural Language, December 2023. arXiv:2312.04965 [cs].

[31] Xiaofeng Yang, Cheng Chen, Xulei Yang, Fayao Liu, and Guosheng Lin. Text-to-Image

Rectified Flow as Plug-and-Play Priors, February 2025. arXiv:2406.03293 [cs].

[32] Tianhe Yu, Saurabh Kumar, Abhishek Gupta, Sergey Levine, Karol Hausman, and Chelsea Finn.
Gradient surgery for multi-task learning. Advances in neural information processing systems,
33:5824–5836, 2020.

[33] Richard Zhang, Phillip Isola, Alexei A. Efros, Eli Shechtman, and Oliver Wang. The unreason-
able effectiveness of deep features as a perceptual metric. In 2018 IEEE/CVF Conference on
Computer Vision and Pattern Recognition, Jun 2018.

12

Supplementary Material

A Effect of LLM and Prompting (φ)

To validate the effectiveness and robustness of SplitFlow, we evaluated our model using different
prompting strategies and various LLMs for prompt decomposition.The prompts used for decom-
position are shown in Box 1 and Box 2. To enhance the prompt decomposition process, several
illustrative examples were included in the instruction to guide the model toward more consistent
semantic partitioning. As shown in Table S1, the proposed SplitFlow consistently outperforms the
baseline, demonstrating its robustness. When using Qwen2 and LLaMA2 for prompt decompo-
sition (with ψ1), we observe improved background preservation, albeit with a slight degradation
in editability compared to Mixtral-7B. When using an alternative prompt (ψ2) for decomposition
and employing Qwen2, we observe a notable improvement in CLIP similarity within the edited
region. In conclusion, across all settings—regardless of the choice of LLM or decomposition prompt
(ψ)—SplitFlow consistently improves both fidelity and editability.

Table S1: Ablation study on PIE-benchmark with different LLMs and prompts.

Baseline

LLM

ψ

-

FlowEdit
-
SplitFlow Mixstral-7B ψ1
ψ1
SplitFlow
ψ1
SplitFlow
SplitFlow Mixstral-7B ψ2
ψ2
SplitFlow
ψ2
SplitFlow

Qwen2
Llama2

Qwen2
Llama2

Structure

Distance ×103 ↓
27.24
25.96
25.49
25.49
25.77
26.10
25.49

Background Preservation

CLIP Similarity

PSNR ↑

LPIPS ×103 ↓ MSE ×104 ↓

SSIM×102 ↑ Whole ↑

Edited ↑

22.13
22.45
22.57
22.55
22.50
22.39
22.57

105.46
102.14
100.78
101.21
101.64
103.17
101.01

87.34
81.99
79.88
80.34
81.00
83.57
80.25

83.48
83.91
84.05
84.02
83.95
83.77
84.03

26.83
26.96
26.87
26.91
26.89
26.92
26.87

23.67
23.83
23.82
23.73
23.80
23.90
23.80

Box1: Prompt (ψ1) for Target Prompt φtgt Decomposition

Given the source caption: "source caption" and the target caption: "target caption",
Write three semantic captions that split the target caption.
List each as a numbered item.

Box2: Prompt (ψ2) for Target Prompt φtgt Decomposition

Given the source sentence: "source sentence" and the target sentence: "target sentence",
Split the target sentence into three concise sentences based on step-by-step changes.
List each as a numbered item.

B Addition Discussions

SplitFlow behavior without explicit sub-prompt count. In our current implementation, we set the
maximum number of sub-target prompts to three in order to avoid excessive computational overhead.
Thus, the target prompt is typically decomposed into three sub-prompts. When this maximum is
not explicitly enforced, the number of sub-prompts (N ) ranges from 2 to 7—generally correlating
with the length and complexity of the target prompt—with an average of 4.2. The results under
this unconstrained setting are provided in the Table S2. While this variant shows slightly lower
performance compared to the default configuration, it still demonstrates meaningful improvements
in both fidelity and editability. We attribute the performance drop to over-segmentation, where the
target prompt is divided into excessively fine-grained fragments, potentially weakening the semantic
coherence of each sub-prompt. Nonetheless, the overall trend remains consistent: decomposing the
editing process into multiple semantically structured sub-target flows contributes positively to the
quality and controllability of the final edits.

Extremely simple cases. In Table S3, we conducted an additional evaluation focusing specifically
on cases where an existing object was changed into a dog, as well as cases where an existing dog
was transformed into a different object. A total of 9 samples were tested, covering various images

1

Table S2: Quantitative comparison results for different prompt numbers.

Method

# of sub-target Model

FlowEdit
SplitFlow(Ours)
SplitFlow(Ours)

prompt

-
max 3
w/o max

SD3
SD3
SD3

Structure

Distance ×103 ↓
27.24
25.96
26.55

Background Preservation

CLIP Similarity

PSNR ↑

LPIPS ×103 ↓ MSE ×104 ↓

SSIM×102 ↑ Whole ↑

Edited ↑

22.13
22.45
22.29

105.46
102.14
104.11

87.34
81.99
84.87

83.48
83.91
83.64

26.83
26.96
26.95

23.67
23.83
23.80

and editing contexts. As shown in the results, our method consistently outperforms FlowEdit across
all metrics. We believe these gains are meaningful, even when taking the associated computational
burden into account.

Table S3: Quantitative comparison results on one sample from PIE benchmark. The sample is edited
with simple editing prompt (cat→dog).

Method

Model

Structure

Background Preservation

CLIP Similarity

Editing Distance ×103 ↓

PSNR ↑

LPIPS ×103 ↓ MSE ×104 ↓

SSIM×102 ↑ Whole ↑

Edited ↑

FlowEdit
SplitFlow(Ours)
∆

SD3
SD3
-

-
-
-

35.23
34.96
-0.27

21.80
21.84
+0.04

84.22
78.80
-5.42

82.17
73.96
-8.21

86.37
87.27
+0.90

28.15
28.38
+0.23

22.35
22.47
+0.12

Statistical Significance Testing. To ensure a fair comparison, we followed the same random seed
as the baseline. Additionally, we conducted three more runs with different seeds to analyze statistical
variation. The table below reports the mean and standard deviation across these runs, demonstrating
the consistency and robustness of our method.

Method

Model

Structure

Background Preservation

CLIP Similarity

Editing Distance ×103 ↓

PSNR ↑

FlowEdit
SplitFlow(Ours)

SD3
SD3

-
-

27.11±0.15
25.90 ± 0.09

22.18±0.05
22.42±0.02

LPIPS ×103 ↓ MSE ×104 ↓
86.54±0.72
104.94±0.48
82.60±0.41
102.48±0.23

SSIM×102 ↑
83.54±0.05
83.83±0.05

Whole ↑

Edited ↑

26.88±0.04
26.93±0.04

23.72±0.06
23.79±0.05

C Mathematical Justification of VFA

Here, we provide a detailed mathematical justification for why VFA improves both fidelity and
editability over mere averaging:

(15)
where gavg = 1
j Skj. Since the proposed Latent Trajectory
K
Projection (LTP) is inspired by gradient conflict resolution techniques in multi-task learning, a
theoretical justification for this approach can be found in Appendix A of [32].

i=1 gi, Skj = ⟨ˆgk, ˆgj⟩ and ak = (cid:80)

⟨¯g, gavg⟩ ≥ ||gavg||2,

(cid:80)K

Recap. For each sub–prompt k ∈ {1, . . . , K} we denote the relative velocity field at time t by

gk := v∆(k)(xtgt(k)

t

, xsrc
t

) = vθ

(cid:0)xtgt(k)

t

, φtgt(k)(cid:1) − vθ

(cid:0)xsrc

t

, φsrc(cid:1).

Following Eq. (12) in the main paper, we set

wk =

j=1⟨ˆgi, ˆgj⟩(cid:1) ,
Step 1. To prove Eq. 15, we first reformulate the inequality in terms of scores ai. The left-hand side
(LHS) becomes:

wk gk.

(cid:80)K

¯g =

k=1

j=1⟨ˆgk, ˆgj⟩(cid:1)

exp(cid:0)(cid:80)K
i=1 exp(cid:0)(cid:80)K

K
(cid:88)

⟨¯g, gavg⟩ =

(cid:42) K
(cid:88)

i=1

wigi,

(cid:43)

gj

=

1
K

K
(cid:88)

j=1

1
K

K
(cid:88)

i=1

wiai

The right-hand side (RHS) becomes:
(cid:42)

∥gavg∥2 =

1
K

K
(cid:88)

i=1

gi,

1
g i

,

K
(cid:88)

j=1

(cid:43)

gj

=

1
K 2

K
(cid:88)

i=1

ai

2

Thus, the original inequality is equivalent to proving: (cid:80)K
Step 2. Gibbs’ inequality states that the Kullback-Leibler (KL) divergence between two probability
distributions is non-negative. Let w = {wi} be our softmax distribution and u = {ui = 1/K} be the
uniform distribution.

i=1 wiai ≥ 1
K

i=1 ai.

(cid:80)K

Substituting wi = eai/Z (where Z = (cid:80)

DKL(w∥u) =

K
(cid:88)

wi log

wi
ui
k eak ) and ui = 1/K:

i=1

≥ 0

K
(cid:88)

i=1

wi(log wi − log(1/K)) ≥ 0

(cid:33)

wiai

− log Z

(cid:32) K
(cid:88)

i=1

(cid:33)

wi

+ log K

(cid:32) K
(cid:88)

i=1

(cid:33)

wi

≥ 0

(cid:32) K
(cid:88)

i=1

Since (cid:80) wi = 1, this simplifies to:

K
(cid:88)

i=1

wiai ≥ log Z − log K = log(Z/K).

Step 3. Jensen’s inequality for a convex function f states that E[f (X)] ≥ f (E[X]). We apply
the logarithmic form, log(E[eX ]) ≥ E[X], using the convex function f (x) = ex and the uniform
distribution over the scores {ai}.

E[ea] =

1
K

K
(cid:88)

i=1

eai =

Z
K

and E[a] =

1
K

K
(cid:88)

i=1

ai

Applying the inequality:

log

(cid:19)

(cid:18) Z
K

≥

1
K

K
(cid:88)

i=1

ai

Step 4. By chaining the inequalities from Step 2 and Step 3, we get:

K
(cid:88)

i=1

wiai ≥ log(Z/K) ≥

1
K

K
(cid:88)

i=1

ai.

This yields the desired inequality from the end of Step 1 and completes the proof:

K
(cid:88)

i=1

wiai ≥

1
K

K
(cid:88)

i=1

ai.

D Algorithm Table of SplitFlow

For a better understanding of the overall pipeline of the proposed SplitFlow, we provide an algorithm
table as shown in Alg. S1 and overall pipeline in Fig. S1. During the decomposition phase, from ηmax
to ηdec, we compute independent flows based on the decomposed sub-target prompts. Following
the setting in FlowEdit, where one-third of the 50 inference steps are skipped (ηmax = 33), and we
adopt the same configuration in our method. Within this phase, each sub-target prompt produces an
independent latent trajectory xF E(k)
, which is aggregated at the final step of the decomposition phase.
First, we apply Latent Trajectory Projection (LTP) to each trajectory to ensure global coherence with
the target direction, resulting in a projected latent xproj(k)
. Next, to preserve the semantic diversity
of individual flows, we perform Velocity Field Aggregation (VFA) by combining the velocity fields
of the projected latents based on cosine similarity. This aggregated latent is then updated using the
original target prompt in a single-flow editing process. And at the last step of editing, we obtain final
edited latent xF E

ti

ti

.

0

3

Figure S1: Detailed pipeline of SplitFlow. Given sub-target prompts, we define independent, de-
composed flows. When the decomposition phase ends at timestep ηdec, we apply Latent Trajectory
Projection (LTP) to obtain the projected sub-target latents. The combined velocity field ¯v∆
t , computed
via Velocity Field Aggregation (VFA), is used to update the projected target latent. The remaining
flow is computed using only the target prompt.

Table S4: Computational cost on PIE-Benchmark. (+X) denotes additional cost from LLM-based
prompt decomposition.

GPU Spec.

Method
FlowEdit NVIDIA A6000
NVIDIA A6000

Ours

Max VRAM (GB)
17.9 (+14.3)
17.9

Inference Time (min)
83 (+20)
57

# of Images
700
700

E Cost Analysis

For the experiments, we used a single NVIDIA A6000 GPU (49GB VRAM). GPU memory usage
and total inference time were measured on the PIE-Benchmark, which includes 700 images. While
the proposed SplitFlow requires 15 additional inference steps compared to the baseline (33 steps), we
also measured the actual computational cost. As summarized in Tab. S4, the total inference time is 57
minutes for FlowEdit and 83 minutes for SplitFlow. Additionally, prompt decomposition using an
LLM takes approximately 20 minutes. Although our method incurs higher computational overhead
than the baseline, it remains efficient overall as it is built upon an inversion-free framework—unlike
inversion-based editing methods, which are significantly more expensive. Furthermore, our method
achieves substantial improvements in both fidelity and editability.

F Additional Qualitative Results

In Fig. S2, we present additional qualitative comparisons using SplitFlow†, our fidelity-enhanced
variant. Unlike all prior methods, our proposed approach is able to successfully reflect the target edits
as specified by the prompts. While some changes can be observed even in regions outside the intended
edit area, our method still shows promising results in maintaining background fidelity—especially
when considering the inherent trade-off between editability and fidelity in image editing tasks. It
is also worth noting that preserving identity-specific or fine-grained appearance details (e.g., exact
person identity) remains a known limitation across nearly all existing editing methods. Our approach
nonetheless pushes the boundary by balancing semantic edit success and visual consistency more
effectively compared with prior works.

In Fig. S3 and Fig. S4, we provide additional qualitative comparisons in more challenging scenarios.
Since SplitFlow is particularly effective when handling complex target prompts, we evaluate our
method under such conditions.
In the first row, FlowEdit fails to modify the text “CAFE” to
“SplitFlow,” instead producing distorted text such as “SPIITFFLOW.” In contrast, our method
successfully edits the text to match the target prompt. Similarly, for the instruction “add a yellow
car,” FlowEdit incorrectly converts an existing van into a yellow car, whereas our method adds a new
yellow car while preserving the original vehicle. In all cases, our method more faithfully reflects the
complex semantics of the target prompts, outperforming FlowEdit in both fidelity and editability.

4

Figure S2: Qualitative comparison of prompt-based image editing methods. Each row corresponds to
a specific editing instruction, where the source prompt is modified into a target prompt. From top to
bottom, the tasks are: (a) change “goat” to “horse”, (b) change “spaceship” to “eagle”, (c) add "dog
bone", (d) chage "teacup" to "cake", (e) change "boat" to "blanket", (f) chage "pink background"
to "pink hearts background", (g) change "mountain" to "garden". The columns show the input
image and the results generated by different models, including Directinv+P2P, RFsolver, FireFlow,
FlowEdit-Flux, FlowEdit-SD3, and SplitFlow†.

5

InputDirectinv+P2PFireFlowFlowEdit-FluxFlowEdit-SD3RFsolverSplitFlow †-SD3a)Change“goat”to“horse”b)Change“spaceship”to“eagle”c)Add“dog bone”d)Change“teacup” to “cake”e)Change“boat”to“blanket”f)Change “pink background” to “pink hearts background”g)Change“mountain”to“garden”Figure S3: Qualitative comparison results with baseline in more complex editing scenarios.

6

Source prompt:  A pink balloon, an umbrella, a blue suitcase, and a orange bag with grass rest against a mossy wall.Target prompt : A red balloon, a woodenstick, a wooden suitcase, and a orange bag with flower rest against a mossy wall.Source prompt: Two elk standing in a clear river surrounded by grassy meadows and distant mountains.Target prompt :  Two futuristic robotic elk that wear Santa cloth standing in snowy riverbank under a soft winter sky surrounded by grassy meadows and distant mountains.Source prompt: Agasstationwithawhiteand redsignthatreads"CAFE”.Thereareseveralcarsparkedinfrontof thegasstationincludingawhitecarand avan.Target prompt: A gas station with a white and red sign that reads "SplitFlow" There are several cars parked in front of the gas station including a white car ,a van, and a yellow car. InputFlowEditSplitFlow (Ours) Figure S4: Qualitative comparison results with baseline in more complex editing scenarios.

7

InputFlowEditSplitFlow (Ours) Source prompt: Two giraffes standing in tall grass, and trees are at the behind.Target prompt : A giraffe and a tiger in a PIXAR style standing in tall grass, with a glowing lantern hanging from the trees.Source prompt: A sunny breakfast scene with avocado scrambled eggs on toast and a cup of coffee, with a fork on the side.Target prompt : A sunny breakfast scene with sliced tomato on toast and a soda can, with a spoon on the side.Source prompt: A Japan Airlines plane parked on the runway under a clear sky.includingawhitecarand avan.Target prompt:A "SplitFlow" Airlines plane parked on the runway under a rainy day. A yellow car parked in front of airplane. Require: Source latent xsrc

0 , source prompt φsrc, sub-target prompts {φtgt(k)}N

k=1, target prompt

Algorithm S1 SplitFlow

φtgt, scheduler timestep {ti}T
0 , xFE(i)

tmax ← xsrc

0

i=0, ηmax, ηdec.

0 + (1 − ti)ε,

ε ∼ N (0, I)

tmax

xsrc
= tixsrc
ti
if i >= ηdec then

1: Initialize xFE
← xsrc
2: for i = ηmax to ηdec do
3:
4:
5:
6:
7:
8:

xFE(k)
ti
end for
if i = ηdec then

for k = 1 to N do
= xsrc

▷ Decomposition Phase
▷ Interpolate xsrc

t

0 + xtgt(k)
ti

− xsrc
ti

▷ Compute independent flow, Eq. (7)

9:

10:

11:

12:

13:

Latent Trajectory Projection (LTP)
xproj(k)
ti

⟨xFE(k)
ti

, ˆxFE
ti

ˆxFE
ti

=

(cid:16)

(cid:17)

⟩

,

xproj
ti = 1

N

(cid:80)N

k=1 xproj(k)
ti

▷ LTP, Eq. (8)-(9)

Velocity Field Aggregation
(xproj(k)
, xsrc
v∆
ti
ti
ti
wa = sof tmax(

) = vθ(xproj(k)
, ti, φtgt(k)) − vθ(xsrc
ti
ti
(cid:69)
(cid:68)
= (cid:80)N
, ˆv∆(b)
j=1 wj · v∆(j)
), ¯v∆
ti
ti

ˆv∆(a)
ti

ti

, ti, φsrc)

▷ VFA, Eq. (10)

▷ VFA, Eq. (12)

▷ Eq. (13)

xFE
ti−1

= xFE
ti

+ ∆ti · (vtgt

ti − vsrc
ti

)

▷ Unified Flow Phase

Compute Unified Latent
xFE
· dti.
ti−1

ti + ¯v∆
ti

= xproj

end if

14:
15:
16:
17:
18: end for
19: for i = ηdec − 1 to 1 do
Compute final flow
20:

end if

21: end for
22: return Final edited latent xFE

0

8

