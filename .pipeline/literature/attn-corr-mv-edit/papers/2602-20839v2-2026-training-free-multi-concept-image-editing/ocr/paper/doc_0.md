Training-Free Multi-Concept Image Editing

Niki Foteinopoulou1

Ignas Budvytis2

Stephan Liwicki1

1Cambridge Research Laboratory, Toshiba Europe
2Independent Researcher
{niki.foteinopoulou, stephan.liwicki}@toshiba.eu
ignas.budvytis@gmail.com

6
2
0
2

r
a

M
3

]

V
C
.
s
c
[

2
v
9
3
8
0
2
.
2
0
6
2
:
v
i
X
r
a

Abstract

Editing images with diffusion models under strict training-
free constraints remains a significant challenge. While re-
cent optimisation-based methods achieve strong zero-shot
edits from text, they struggle to preserve identity and cap-
ture intricate details, such as facial structure, material tex-
ture, or object-specific geometry, that exist below the level
of linguistic abstraction. To address this fundamental gap,
we propose Concept Distillation Sampling (CDS). To the
best of our knowledge, we are the first to introduce a uni-
fied, training-free framework for target-less, multi-concept
image editing. CDS overcomes the linguistic bottleneck
of previous methods by integrating a highly stable distilla-
tion backbone (featuring ordered timesteps, regularisation,
and negative-prompt guidance), with a dynamic weighting
mechanism. This approach enables the seamless composi-
tion and control of multiple visual concepts directly within
the diffusion process, utilising spatially-aware priors from
pretrained LoRA adapters without spatial interference. Our
method preserves instance fidelity without requiring refer-
ence samples of the desired edit. Extensive quantitative
and qualitative evaluations demonstrate consistent state-of-
the-art performance over existing training-free editing and
multi-LoRA composition methods on the InstructPix2Pix
and ComposLoRA benchmarks. Code will be made publicly
available.

1. Introduction

Recent advances in conditional
image generation have
brought us remarkably close to human-level quality in both
image creation and editing [18, 28, 29, 33]. This progress
is largely driven by diffusion models trained on vast, di-
verse datasets [34, 40], which enable high-fidelity synthe-
sis guided by flexible conditioning signals such as text,
sketches, or images. Among these, text-to-image diffusion
models have become particularly influential, thanks to their
intuitive natural-language control, which often allows high-

Figure 1. Our method enables training-free, concept-based image
editing with diffusion models. By unifying an optimisation objec-
tive with LoRA-driven concept composition, we enable multiple
semantic or visual concepts, such as facial structure, clothing, ob-
jects, or backgrounds captured in Dreambooth-style LoRAs to be
combined and controlled directly within the diffusion process that
would be impossible to adequately describe in text alone. This
approach preserves concept identity and fine-grained details while
supporting complex edits, bridging the gap between text-based and
visual concept-driven control.

level control without requiring task-specific fine-tuning.

However, editing existing images poses a subtler chal-
lenge than generating them from scratch. Effective edit-
ing requires not only semantic understanding but also
content consistency, ensuring that the edited image re-
mains recognisably the same subject. Recent training-free
optimisation-based methods such as Delta Denoising Score
(DDS) [8] achieve impressive zero-shot edits by refining
the Score Distillation Sampling (SDS) objective [27], pro-
viding strong semantic control when an edit can be clearly
language alone is
expressed in natural language. Yet,
an insufficient descriptor for all visual concepts. Many
attributes defining identity, such as structure, texture, or
object-specific geometry, exist below the level of linguistic
abstraction. As a result, DDS often fails when edits involve
multiple entities or concept-specific features that cannot be
captured purely by text prompts.

In parallel, personalisation methods such as Dream-
Booth [31] and Low-Rank Adaptation (LoRA) [9] have
demonstrated how instance-specific information can be en-
coded directly into a diffusion model’s parameters. LoRAs

 
 
 
 
 
 
effectively serve as compact concept representations, em-
bedding appearance, style, or identity traits that text cannot
describe. However, current multi-LoRA composition tech-
niques [6, 24, 41] are primarily designed for text-to-image
generation, not for editing existing images where spatial
alignment and subject consistency must be maintained.

To bridge this gap, we propose Concept Distillation
Sampling (CDS), a novel method for preserving identity
when composing multiple LoRAs in image editing. Our
work unifies optimisation-based image editing and LoRA-
based concept composition into a single framework for
concept-aware, instance-consistent editing. DDS offers pre-
cise local control via optimisation, while LoRAs provide
low-level, semantically grounded priors that anchor edits
to specific concepts or instances. Combining the two en-
ables edits that are both semantically meaningful and visu-
ally consistent across multiple concepts (Figure 1). Here, a
concept denotes any coherent visual attribute encoded by a
LoRA adapter that text alone cannot capture. Each LoRA
thus serves as a reusable latent prior and low-level anchor
within the optimisation loop (Figure 2), enabling controlled,
consistent multi-concept editing.

To the best of our knowledge, we are the first to intro-
duce a unified, training-free framework that combines the
tasks of multi-LoRA composition and image editing. CDS
effectively overcomes the linguistic bottleneck of previous
distillation methods by optimising and anchoring the edit-
ing process in the certainty of the LoRA adapters. Our pro-
posed CDS framework comprises two synergistic compo-
nents: First, we introduce an optimised improvement upon
previous distillation sampling works for 2D text-guided im-
age editing. By revisiting DDS, we identify and resolve key
design factors that limit stability and edit fidelity through
principled refinements in timestep ordering, regularisation,
and negative-prompt guidance. Second, we introduce a
mechanism that dynamically weighs the contribution of
each concept-LoRA. This mechanism performs patch-wise
weighting of multiple LoRA outputs based on their feature
similarity with the base model’s output, allowing multiple
concepts to be seamlessly composed and controlled directly
within the diffusion process (Figures 1 and 2).

Furthermore, our method is truly generalisable. Any
concept-LoRA can be incorporated into the editing process
without requiring reference samples of the desired final edit.
Recent works [23] explore the idea of concept based image
editing, however, requiring target images for novel concept
composition is inherently counter-intuitive to the goal of
creating unique, synthetic edits. CDS bypasses this limita-
tion entirely, yielding stable, spatially-aware, and concept-
preserving edits under a strict training-free constraint. Our
contributions are summarised as follows:

1. We propose Concept Distillation Sampling (CDS), the
training-free framework that combines

first unified,

multi-LoRA composition with optimisation-based im-
age editing, enabling controllable edits that preserve
style, object, or character identities that text alone cannot
describe.

2. The first component of CDS is a refined delta-denoising
formulation that improves stability and fidelity in zero-
shot editing, coupled with a novel dynamic weighting
method that patch-wise balances the contribution of mul-
tiple concept-LoRAs without retraining.

3. We are the first to formalise the combined challenge
of zero-shot multi-LoRA composition and training-free
image editing. Furthermore, we demonstrate that CDS
generalises across diverse editing scenarios From text-
driven zero-shot edits to complex pose transformations
in InstructPix2Pix [1] and multi-element composition
on ComposLoRA [41], CDS achieves state-of-the-art re-
sults, proving vastly superior to naive adaptations of ex-
isting text-to-image composition methods (e.g., strate-
gies like Switch or Merge applied to editing).

2. Related Work

Diffusion-based Editing: Recent diffusion-based editing
methods adapt text-to-image models for image modification
by exploiting semantic priors. Approaches like Prompt-
to-Prompt [25], Plug-and-Play, DiffEdit [3], and MasaC-
trl [2] use attention manipulation, masking, or diffusion in-
version for localised, text-guided edits, while Null-Text [25]
inversion enhances reconstruction fidelity. However, their
reliance on text conditioning often compromises instance
preservation, especially for personalised or multi-concept
edits. Optimisation-based methods such as SDS [27] align
parametric representations with diffusion priors but can
cause unwanted global changes. Recent work like Dream-
Catalyst [15] improves SDS by treating it as a diffusion re-
verse process for faster identity preservation, though it re-
mains inherently restricted to 3D scene editing. DDS [8]
mitigates this via differential gradients, and PDS [16] adds
regularisation to retain image composition (Sec. 3). Yet,
these methods randomly sample steps and remain confined
strictly to text-to-image edits. Our proposed CDS extends
these directions by optimising a DDS formulation that inte-
grates ordered timesteps, posterior regularisation, and neg-
ative prompt guidance for stable, multi-concept composi-
tional editing, as shown in Figure 4.

Composable Text-to-Image Generation seeks
to
synthesise images that coherently blend several user-
defined concepts. Early work used structured condition-
ing—layouts or scene graphs—to improve compositional-
ity [7, 13, 39]. Diffusion-based methods later refined the
generative process or prompting to handle multi-concept in-
puts [5, 11, 17, 20, 26], but often depend on prompt design
and struggle with rare or personalised elements. Modular
systems [4, 19, 21, 37] combine separately trained models

yet require heavy fine-tuning. We instead propose CDS, a
unified training-free framework that dynamically composes
LoRA adapters for spatially aware, fine-grained integration
directly into the image editing process.
LoRA-Based Skill Composition.

LoRA provides
lightweight personalisation for large diffusion models [31,
38] in image generation. Approaches such as LoRAHub,
ZipLoRA, and related mixture- or hypernetwork-based
schemes [10, 32, 35, 36, 42] combine multiple LoRAs
through learned weighting, but require supervision and of-
fer limited generalisation. Arithmetic or attention-driven
merging (LoRA Merge, CLoRA) [12, 24] and inference-
time strategies (LoRA Switch, Composite, MultiLFG) [30,
41, 43] avoid retraining yet suffer from instability and inef-
ficiency as LoRAs accumulate. LoRAtorio [6] proposes us-
ing the distance of LoRA-enhanced model predictions from
that of the base model as a measure of certainty, but does not
use it for image editing. None of the multi-LoRA compo-
sition methods is implemented in image editing to demon-
strate a concept-based generation that is controllable. More
recently, [23] explored dynamic LoRA mixing for concept-
based visual analogies; however, their approach relies on
reference samples of the target edit to guide the transforma-
tion, which severely restricts the generation of unique, syn-
thetic edits where such targets are unavailable. None of the
existing multi-LoRA composition methods are formulated
for training-free, target-less image editing. To our knowl-
edge, CDS is the first framework to formalise the multi-
concept editing task, allowing seamless and controllable in-
tegration of multiple concepts without requiring reference
images of the desired edit.

3. Preliminaries

Score Distillation Sampling (SDS): Score Distillation
Sampling (SDS) [27] leverages pretrained diffusion mod-
els to optimise a parametric image or 3D representation xθ
where θ are the image parameters, by matching the model’s
predicted noise to that of a frozen teacher network ϵθ(zt, y)
conditioned on a text prompt y. The SDS gradient can be
written as

∇θLSDS = Et,ϵt

(cid:20)
w(t) (cid:0)ϵθ(zt, y) − ϵt

(cid:21)

,

(cid:1) ∂z0
∂θ

(1)

where w(t) is a time-dependent weighting term and zt de-
notes the noisy latent corresponding to xθ. The timesteps t
are uniformly randomly sampled, ensuring denoising across
varying noise magnitudes rather than following the forward
diffusion order. Although SDS provides an effective means
for optimising image parameters under text guidance, it of-
ten introduces undesired global updates when used for edit-
ing ( Figure 4).

Delta Denoising Score (DDS): To mitigate the spurious
gradients of SDS in image editing, Delta Denoising Score

Figure 2. Overview of our CDS image editing framework.
We integrate multiple LoRA adapters into the image optimi-
sation loop, enabling spatially-aware, concept-preserving edits
across multiple concepts. The denoising trajectory follows ordered
timesteps, allowing precise control over pose, style, and semantic
attributes while maintaining overall composition.

(DDS) [8] removes the source-conditioned denoising com-
ponent from the target’s score estimate, leaving only the
differential (“delta”) signal corresponding to the semantic
change between prompts. The DDS gradient is given by:

∇θLDDS = Et,ϵt

(cid:104)

w(t) (cid:0)ϵθ(xtgt

t

, ytgt, t)
, ysrc, t)(cid:1)(cid:105) ∂xtgt

0
∂θ

(2)

,

− ϵθ(xsrc

t

t

t

and xtgt

where xsrc
denote the noised versions of the
source and target latents, respectively, while ysrc and ytgt
are their associated prompts. When the prompts coincide
(ytgt= ysrc), the DDS gradient vanishes, thus preserving
unedited regions. This formulation leads to more localised
targeted edits with reduced blurring, although unintentional
environment edits are not entirely eradicated.

t −ˆϵsrc

To further constrain the distillation process, PDS [16]
and DreamCatalyst [15] in 3D/Nerf editing explore align-
ing the posterior trajectories between source and target do-
mains.
In practice, this introduces a regularisation term
scaling with the difference between the source and target la-
tents (ˆϵtgt
0 ). However, these formulations
rely on time-dependent weighting functions derived strictly
from the base model’s variance schedule. As a result, when
deviating from uniform random timestep sampling—such
as when applying sequential ordering for structural fidelity
in more aggressive edits, these coefficients vanish failing to
edit.

t or xtgt

0 −xsrc

4. Concept Distillation Sampling

In this section, we formalise the problem of target-less,
multi-concept image editing. To solve this, we intro-
duce Concept Distillation Sampling, a unified training-
free framework. CDS comprises two core innovations:
a regularised, timestep-ordered distillation objective that
guarantees structural stability, and a dynamic concept-

weighting mechanism that seamlessly composes multiple
LoRA adapters without spatial interference. An overview
is provided in Figure 2.

Problem Formulation: We address the task of zero-
shot concept-based image editing. In this context, a “con-
cept” refers to any semantically meaningful attribute that
can be encoded via a LoRA adapter (e.g. a specific charac-
ter identity, object geometry, or artistic style) that is encoded
within a personalised LoRA adapter, but which cannot be
adequately isolated or described by natural language alone.
Each concept is assumed to be learned independently, to re-
flect truly in-the-wild zero-shot settings.

Given a source image xsrc, a target

text prompt
ytgt, and a set of N concept-encoding LoRA modules
{lora1, lora2, . . . , loraN }, our objective is to synthesise a
target image xtgt. This image must preserve the unedited
structural foundations of xsrc while seamlessly integrating
the non-linguistic concepts dictated by the LoRAs. We en-
force a strict zero-shot constraint, that is, no reference sam-
ples of the desired final edit are available to guide the spatial
composition. To achieve this, the editing process must sat-
isfy two conditions simultaneously. First, the parametrised
target xtgt
0 must be optimised such that the differential noise
aligns with the desired semantic shift:

ϵbase(xtgt

t

, ytgt, t) − ϵbase(xsrc

t

, ysrc, t) ≈ xtgt

0 − xsrc

0 . (3)

Second, the standard base noise estimate ϵbase must be
dynamically replaced by a spatially aware, composite noise
prediction derived from the N independent LoRA modules,
preventing concept clash.

4.1. CDS Optimisation Objective

Standard distillation objectives sample timesteps t ∼
U(0, 1) uniformly at random. While this promotes gener-
alisation across noise levels, it fundamentally ignores the
temporal structure of the diffusion reverse process, where
early steps dictate high-frequency structural edges and later
steps govern low-frequency stylistic rendering. To anchor
the concept editing process, CDS enforces a strict descend-
ing timestep order, 1 > u > · · · > v > 0. This forces a
coarse-to-fine denoising trajectory (Figure 3). However, de-
terministic ordering introduces destabilising gradients if un-
constrained. To counter this without suffering the vanishing
gradients of prior trajectory alignment works, we propose a
robust, schedule-independent regularisation objective:

∇θLCDS =Et,ϵt,ϵt−1

0 − xsrc
0 |

(cid:104)(cid:0)η |xtgt
t )(cid:1) ∂xtgt

0
∂θ

(4)

(cid:105)

,

+ (ˆϵtgt

t − ˆϵsrc

t

t

and ˆϵtgt

where ˆϵsrc
are the respective predicted noises, and
η is a static hyperparameter governing the strength of la-
tent alignment. This explicit formulation prevents coeffi-
cients from decaying during sequential stepping, as opposed
to [16] where ordered timesteps result to a zero derivative
and thus no edit. To further guide the optimisation against
degenerate visual modes commonly induced by aggressive
LoRA conditioning, we integrate negative prompt guidance
directly into the optimisation loop:

ˆϵguided(zt, y+, y−, t) =(1 + λ)ϵ(zt, y+, t)

− λϵ(zt, y−, t),

(5)

where λ dictates the classifier-free guidance scale. To-
gether, timestep ordering, explicit regularisation, and neg-
ative guidance form a highly stable distillation backbone
capable of supporting complex conceptual shifts.

4.2. Dynamic Concept Weighting

While the LCDS objective provides the vehicle for stable
text-guided editing, the core of concept-based editing lies in
composing multiple LoRA adapters without concept clash-
ing. A na¨ıve merge of LoRA weights often affects instance
fidelity especially as multiple LoRAs as composed [41] and
creates severe spatial artifacts, even in the simpler image
generation task. We propose a dynamic, inference-time
weighting mechanism that assesses the spatial “confidence”
of each concept at every denoising step. Our core intuition
is that if a LoRA-enhanced model produces a noise predic-
tion highly similar to the unmodified base model in a spe-
cific spatial region, that LoRA is not contributing meaning-
ful concept-specific information to that region. On the con-
trary, where the prediction diverges strongly from the base
model, the LoRA is actively injecting its encoded concept.
Let ϵbase(zt, t, c) be the noise prediction of the frozen
base model, and ϵlorai(zt, t, c) be the prediction of the i-
th LoRA adapter. At each timestep t, we extract the spa-
tial feature maps and partition them into P non-overlapping
patches. We define a flattening function ψ that maps these
spatial features into a set of patch vectors:

Pt

base = ψ(ϵbase(zt, t, c)),
Pt
i = ψ(ϵlorai(zt, t, c)).

(6)

For every patch p ∈ {1, . . . , P }, we compute the cosine
similarity between the base model’s patch and the corre-
sponding patch from the i-th LoRA:

i,p = ⟨Pt
St

base,p, Pt

i,p⟩cos.

(7)

High similarity indicates low concept injection. Therefore,
we compute the adaptive spatial weight ωt
i,p for each LoRA
patch by applying a temperature-scaled SoftMin operation
across all N concepts:

Figure 3. Visualisation of timestep-ordered denoising. Comparison between the source image, ∇θLCDS at intermediate optimisation
steps, and the final target image. Unlike DDS [8], which samples timesteps uniformly at random, our method enforces a strict descending
timestep order, enabling a coarse-to-fine denoising trajectory as is evident from the visualised gradients. Early steps capture high-frequency
structural details such as edges, while later steps refine lower-frequency and stylistic components, resulting in a more coherent and stable
edit.

neighbour interpolation, denoted as Wt
i.The final, multi-
concept conditional noise prediction used within the LCDS
optimisation loop is thus constructed dynamically:

˜ϵconcept(zt, t, c) =

N
(cid:88)

i=1

Wt

i ⊙ ϵlorai(zt, t, c),

(9)

where ⊙ denotes the Hadamard product. By evaluating con-
cept confidence iteratively and spatially, CDS ensures that
distinct elements, such as a specific character’s face from
one LoRA and a unique clothing style from another, can
seamlessly be composed in the edited image without con-
cept confusion, while maintaining source image structure.

Figure 4. Comparison of our optimisation objective vs baselines.
Our method produces better results for the target subject with sim-
ilarly perceived changes in the background.

5. Results

5.1. Implementation Details

i,p = SoftMinτ (St
ωt

i,p) =

i,p/τ )

exp(−St
j=1 exp(−St

j,p/τ )

(cid:80)N

,

(8)

where the temperature τ modulates the sharpness of the spa-
tial isolation. These patch-wise weights are then upsam-
pled back to the original spatial dimensions via nearest-

For a fair comparison with previous works, we select stable-
diffusion-v1.5 [29] as the backbone for all experiments.
For experiments on InstructPix2Pix, we select 1000 images
from the train set for all zero-shot text-guided comparisons
of our optimisation objective against baseline DDS. We use
a guidance scale s = 10, and image size 512 × 512 and
checkpoint “runwayml/stable-diffusion-v1-5”.

For our multi-concept editing experiments, we build
upon the setup of [41], using ComposLoRA tests that in-

clude 22 pre-trained LoRAs spanning characters, clothing,
styles, backgrounds, and objects, and modify from text-
to-image generation to image-editing. We use the “Real-
istic Vision V5.1” and “Counterfeit-V2.5” checkpoints for
realistic and anime-style images, respectively. For the re-
alistic subset, a guidance scale s = 7, and image size
512 × 512; for the anime subset we use s = 10. DPM-
Solver++ [22] is used as the sampler, with all LoRAs scaled
by a weight of 0.8. We empirically set the temperature
τ = 0.002. For all experiments, we set the size of each
patch to 2 × 2. For all experiments, we select 300 denoising
steps and set η = 0.5. Since our method operates at infer-
ence time, all experiments are run on a single RTX A6000
GPU. Results are averaged over three runs. We provide an
extended sensitivity analysis of hyperparameters in Sec. A.

5.2. Quantitative Evaluation of Image Editing

Text-Guided Editing: We first evaluate the core distilla-
tion objective of CDS on the InstructPix2Pix benchmark
in Tab. 1. By isolating the optimisation backbone (or-
dered timesteps, regularisation, and negative prompts), we
demonstrate its stability over prior distillation methods. Our
method achieves a statistically significant improvement in
CLIPScore over previous SoTA at 99% confidence interval,
while maintaining comparable LPIPS, visualised in Fig-
ure 4.

Table 1. Quantitative Evaluation of our optimisation method
against previous SoTA, on InstructPix2Pix. Our method
achieves statistically significant
improvements in CLIPScore
while maintaining comparable LPIPS.

CLIPScore↑

LPIPS↓

DiffusionClip‡
PnP‡
InstructPix2Pix‡
DDS‡
PDS(cid:134)
Ours

0.251 ± 0.022
0.221 ± 0.036
0.219 ± 0.037
0.225 ± 0.031
0.298 ± 0.044
0.308 ± 0.042*
‡Reported in [8]
(cid:134)Adaptation of algorithm presented in [16] for RGB
images
* statistically significant at 99% confidence interval.

0.572 ± 0.0594
0.310 ± 0.075
0.322 ± 0.215
0.104 ± 0.061
0.096 ± 0.033
0.100 ± 0.042

Multi-Concept Editing (Full CDS): To evaluate the effec-
tiveness of our method in multi-concept editing, we eval-
uate the full CDS framework, which integrates our regu-
larised distillation objective with dynamic concept weight-
ing. We compare our proposed CDS against three exist-
ing multi-LoRA strategies: Composite [41], Switch [41],
and Merge [12], selected as they have publicly available
code that can be adopted to image editing, without multi-
ple inference steps. For each configuration, we generate

scenes containing N distinct LoRAs, each representing a
different concept from the ComposLoRA testbed (character,
clothing, object, background or style). We then apply our
method to simultaneously edit all N entities into different
but semantically consistent counterparts (e.g., character1 →
character2, clothing1 → clothing2). This process is repeated
across all valid concept combinations in the testbed to en-
sure a comprehensive evaluation of both cross-concept con-
sistency and edit controllability.

In Tab. 2, our method achieves the lowest LPIPS
across nearly all configurations, indicating stronger concept
preservation and spatial consistency. CLIPScore remains
on par or higher than baselines but saturates with more
concepts, likely due to modality gaps and prompt ambigu-
ity, suggesting that alone it’s insufficient to capture percep-
tual and compositional quality in multi-concept edits. We
see, however, that all methods have CLIPScores in simi-
lar ranges, which indicates that CLIPScore is adequate to
measure whether the generic object is included, but not if
the specific concept and instance are represented, thus high-
lighting the need for qualitative evaluation.

5.3. Qualitative Evaluation via GPT-4V and Human

Ranking

(a) Win Rate (pairwise compari-
son).

(b) Image and Composition Quality.

Figure 5. Comparison of our CDS framework against previ-
ous LoRA-composition methods, evaluated using GPT-4V. Our
method achieves higher perceived image and composition quality,
with consistently higher pairwise win rates.

Since CLIPScore alone cannot capture compositional
quality, we complement it with qualitative evaluations us-
ing GPT-4V and human studies. Examples can be seen
in Sec. B. GPT-4V scores and pairwise win rates against
Switch, Composite, and Merge are shown in Figure 5b
and Figure 5a. Human evaluators likewise ranked our
method highest for image quality and concept integration,
with the lowest average rank in Tab. 3, followed closely by
Switch. Additional results can be seen in Sec. B.

5.4. Pose Changes Under Concept Preservation

By unifying dynamic concept weighting with our distil-
lation objective, CDS successfully handles complex edits
involving simultaneous pose and semantic changes. As
shown in Figure 6, it maintains subject fidelity across pose

Table 2. Quantitative Evaluation of of Concept Distillation Sampling (CDS).
Performance comparison across four LoRA composition strategies for different numbers of LoRAs on ComposLoRA testbed.
Bold values indicate statistical significance at the 99% confidence interval.

N = 2

N = 3

N = 4

N = 5

CDS
Composite
Switch
Merge

CLIPScore↑
0.340 ± 0.030
0.351 ± 0.021
0.350 ± 0.021
0.346 ± 0.016

LPIPS↓
0.401 ± 0.174
0.542 ± 0.150
0.456 ± 0.145
0.547 ± 0.133

CLIPScore↑
0.361 ± 0.022
0.369 ± 0.019
0.361 ± 0.021
0.352 ± 0.018

LPIPS↓
0.461 ± 0.158
0.613 ± 0.129
0.485 ± 0.147
0.601 ± 0.112

CLIPScore↑
0.370 ± 0.019
0.377 ± 0.018
0.367 ± 0.020
0.354 ± 0.021
(a) Reality

LPIPS↓
0.534 ± 0.104
0.644 ± 0.077
0.467 ± 0.128
0.634 ± 0.067

CLIPScore↑
0.368 ± 0.059
0.363 ± 0.057
0.363 ± 0.057
0.346 ± 0.061

LPIPS↓
0.503 ± 0.082
0.664 ± 0.039
0.487 ± 0.108
0.662 ± 0.038

N = 2

N = 3

N = 4

N = 5

CDS
Composite
Switch
Merge

CLIPScore↑
0.324 ± 0.026
0.324 ± 0.029
0.331 ± 0.028
0.341 ± 0.026

LPIPS↓
0.321 ± 0.096
0.658 ± 0.057
0.378 ± 0.07
0.388 ± 0.091

CLIPScore↑
0.327 ± 0.027
0.320 ± 0.031
0.335 ± 0.03
0.341 ± 0.03

LPIPS↓
0.313 ± 0.084
0.67 ± 0.068
0.368 ± 0.053
0.428 ± 0.091

CLIPScore↑
0.331 ± 0.027
0.327 ± 0.026
0.339 ± 0.025
0.340 ± 0.026
(b) Anime

LPIPS↓
0.314 ± 0.079
0.668 ± 0.058
0.316 ± 0.047
0.473 ± 0.094

CLIPScore↑
0.318 ± 0.029
0.310 ± 0.022
0.331 ± 0.024
0.331 ± 0.022

LPIPS↓
0.306 ± 0.067
0.663 ± 0.039
0.319 ± 0.043
0.498 ± 0.084

Total
CLIPScore↑
0.359 ± 0.032
0.365 ± 0.028
0.360 ± 0.029
0.349 ± 0.029

Total
CLIPScore↑
0.325 ± 0.027
0.320 ± 0.027
0.334 ± 0.027
0.338 ± 0.026

LPIPS↓
0.474 ± 0.129
0.615 ± 0.098
0.473 ± 0.132
0.610 ± 0.087

LPIPS↓
0.314 ± 0.082
0.665 ± 0.055
0.345 ± 0.053
0.447 ± 0.090

Figure 6. Examples of our method under different editing conditions. Our approach enables consistent and coherent edits across
diverse scenarios, including pose changes, facial expression modifications, and element or object swaps (e.g., between different characters
and environmental components). Each pair demonstrates the method’s ability to preserve subject and visual fidelity while adapting to the
intended transformation.

and expression variations while preserving key composi-
tional features in multi-LoRA edits.

Table 3. Human evaluation comparing our CDS framework to
previous LoRA-composition methods. In line with GPT-4V as-
sessments, human raters consistently preferred our method, which
achieved the lowest average rank and most frequent first-place se-
lections (highest win rate).

Avg. Rank↓ Win Rate↑

CDS
Compose
Switch
Merge

1.90
2.62
2.49
3.00

38%
31%
25%
5%

Table 4. CDS Core Objective Ablation. We establish a baseline
with standard DDS (300 steps unless indicated) and iteratively in-
troduce our objective components to isolate their effects. Our uni-
fied formulation achieves the optimal balance between executing
semantic changes and maintaining structural integrity.

DDS (200 steps)
DDS

CLIPScore↑

LPIPS↓

0.225 ± 0.031
0.305 ± 0.039

0.104 ± 0.061
0.264 ± 0.061

Strict Timesteps (+DDS)
Regularisation (+DDS)
Negative Prompts (+DDS)
Full CDS

0.332 ± 0.032
0.291 ± 0.041
0.318 ± 0.040
0.308 ± 0.042

0.461 ± 0.076
0.081 ± 0.033
0.319 ± 0.076
0.100 ± 0.042

5.5. Ablation

As shown in Tab. 4, enforcing ordered timesteps increases
both metrics, reflecting stronger structural changes consis-
tent with more pronounced edits. In contrast, adding regu-
larisation lowers both metrics, indicating overly conserva-
tive optimisation that can suppress edits entirely. Balancing
these competing forces within the CDS objective produces
the best trade-off between edit strength and perceptual fi-
delity, aligning with empirical visual inspection. Additional
ablations on the effect of chosen hyperparameters can be
found in Sec. A.

6. Limitations and Error Analysis

Despite its training-free design, our method incurs non-
negligible computational cost. Runtime increases approx-
imately linearly with the number of LoRA adapters, as each
adapter contributes a separate noise prediction. On an RTX
A6000, a 512×512 edit with five LoRAs requires 44s com-
pared to 27s for a text-guided edit using only the base CDS
objective. While feasible for offline editing, this limits in-
teractive use. However, we highlight that the noise predic-
tions for each LoRA are computationally independent op-
erations. Therefore, in a production environment, the pro-
cess is inherently parallelisable (e.g. across parallel streams
or devices), effectively decoupling latency from the num-

Figure 7. Samples generated from the base model using text
descriptions. We observe distortions in the face, additional limbs,
missing concepts, and inconsistent knowledge of characters and
objects, all of which affect downstream tasks.

ber of concepts, only bounded by compute resources. Per-
formance also depends on the quality and mutual align-
ment of LoRA adapters. Variability in publicly available
LoRAs (e.g., inconsistent training data or rank) can intro-
duce imbalance, occasionally biasing the composite output
toward dominant adapters. Finally, generation quality re-
mains bounded by the base model: artefacts such as du-
plicated limbs or entangled concepts (e.g., prompts such
as “raise arm” that also cause a smile) stem from the base
model’s inherent priors, and are not explicitly addressed by
our method (Figure 7).

7. Conclusion

We present Concept Distillation Sampling (CDS), a novel,
training-free framework for zero-shot, concept-based image
editing. By integrating a robust, regularised distillation ob-
jective with a dynamic spatial concept-weighting mecha-
nism, our method enables fine-grained, multi-concept ed-
its without retraining or the need for target reference im-
ages. CDS successfully overcomes the linguistic limita-
tions of text-only editing, maintaining strict subject fidelity
even under complex transformations, such as simultaneous
pose and semantic changes across multiple conceptual el-
ements. Extensive quantitative and qualitative evaluations
demonstrate state-of-the-art performance across both text-
guided and multi-concept edits, establishing a strong base-
line for highly controllable, concept-driven image manipu-
lation.

References

[1] Brooks, T., Holynski, A., Efros, A.A.:

Instructpix2pix:
Learning to follow image editing instructions. arXiv preprint
arXiv:2211.09800 (2022) 2, 1

[2] Cao, M., Wang, X., Qi, Z., Shan, Y., Qie, X., Zheng, Y.:
Masactrl: Tuning-free mutual self-attention control for con-
sistent image synthesis and editing. In: Proceedings of the

IEEE/CVF international conference on computer vision. pp.
22560–22570 (2023) 2

[3] Couairon, G., Verbeek, J., Schwenk, H., Cord, M.: Diffedit:
Diffusion-based semantic image editing with mask guidance.
arXiv preprint arXiv:2210.11427 (2022) 2

[4] Du, Y., Li, S., Mordatch, I.: Compositional visual generation
with energy based models. Advances in Neural Information
Processing Systems 33, 6637–6647 (2020) 2

[5] Feng, W., He, X., Fu, T.J., Jampani, V., Akula, A.R.,
Narayana, P., Basu, S., Wang, X.E., Wang, W.Y.: Training-
free structured diffusion guidance for compositional text-
to-image synthesis. In: The Eleventh International Con-
ference on Learning Representations (2023), https://
openreview.net/forum?id=PUIqjT4rzq7 2
[6] Foteinopoulou, N., Budvytis, I., Liwicki, S.: Loratorio: An
intrinsic approach to lora skill composition. arXiv preprint
arXiv:2508.11624 (2025) 2, 3

[7] Gafni, O., Polyak, A., Ashual, O., Sheynin, S., Parikh, D.,
Taigman, Y.: Make-a-scene: Scene-based text-to-image gen-
eration with human priors. In: European Conference on
Computer Vision. pp. 89–106. Springer (2022) 2

[8] Hertz, A., Aberman, K., Cohen-Or, D.: Delta denoising
score. In: Proceedings of the IEEE/CVF International Con-
ference on Computer Vision (ICCV). pp. 2328–2337 (Octo-
ber 2023) 1, 2, 3, 5, 6

[9] Hu, E.J., Shen, Y., Wallis, P., Allen-Zhu, Z., Li, Y., Wang,
S., Wang, L., Chen, W., et al.: Lora: Low-rank adaptation of
large language models. ICLR 1(2), 3 (2022) 1

[10] Huang, C., Liu, Q., Lin, B.Y., Pang, T., Du, C., Lin, M.: Lo-
rahub: Efficient cross-task generalization via dynamic lora
composition. In: Conference on Language Modeling (2024)
3

[11] Huang, L., Chen, D., Liu, Y., Shen, Y., Zhao, D., Zhou,
J.: Composer: creative and controllable image synthesis
with composable conditions. In: Proceedings of the 40th
International Conference on Machine Learning. ICML’23,
JMLR.org (2023) 2

[12] Hugging Face: Merging loras. https://huggingface.
co / docs / diffusers / en / using - diffusers /
merge_loras (2024), accessed: 2025-06-09 3, 6

[13] Johnson, J., Gupta, A., Fei-Fei, L.: Image generation from
scene graphs. In: Proceedings of the IEEE conference on
computer vision and pattern recognition. pp. 1219–1228
(2018) 2

[14] Kendall, M.G., Smith, B.B.: The problem of m rankings. The

annals of mathematical statistics 10(3), 275–287 (1939) 5

[15] Kim, J., Lee, S., Shin, J., Choi, J., Shim, H.: Dreamcatalyst:
Fast and high-quality 3d editing via controlling editability
and identity preservation. In: The Thirteenth International
Conference on Learning Representations (2025), https:
//openreview.net/forum?id=FA5ZAJlv96 2, 3

[16] Koo, J., Park, C., Sung, M.: Posterior distillation sampling.

In: CVPR (2024) 2, 3, 4, 6

[17] Kumari, N., Zhang, B., Zhang, R., Shechtman, E., Zhu, J.Y.:
Multi-concept customization of text-to-image diffusion. In:
Proceedings of the IEEE/CVF conference on computer vi-
sion and pattern recognition. pp. 1931–1941 (2023) 2

[18] Labs, B.F., Batifol, S., Blattmann, A., Boesel, F., Con-
sul, S., Diagne, C., Dockhorn, T., English, J., English, Z.,
Esser, P., Kulal, S., Lacey, K., Levi, Y., Li, C., Lorenz, D.,
M¨uller, J., Podell, D., Rombach, R., Saini, H., Sauer, A.,
Smith, L.: Flux.1 kontext: Flow matching for in-context im-
age generation and editing in latent space (2025), https:
//arxiv.org/abs/2506.15742 1

[19] Li, S., Du, Y., Tenenbaum, J.B., Torralba, A., Mordatch,
I.: Composing ensembles of pre-trained models via it-
erative consensus. In: The Eleventh International Con-
ference on Learning Representations (2023), https://
openreview.net/forum?id=gmwDKo-4cY 2
[20] Lin, K., Yang, Z., Li, L., Wang, J., Wang, L.: Designbench:
Exploring and benchmarking dall-e 3 for imagining visual
design. arXiv preprint arXiv:2310.15144 (2023) 2

[21] Liu, N., Li, S., Du, Y., Tenenbaum, J., Torralba, A.: Learning
to compose visual relations. Advances in Neural Information
Processing Systems 34, 23166–23178 (2021) 2

[22] Lu, C., Zhou, Y., Bao, F., Chen, J., Li, C., Zhu, J.: Dpm-
solver++: Fast solver for guided sampling of diffusion prob-
abilistic models. arXiv preprint arXiv:2211.01095 (2022) 6
[23] Manor, H., Gal, R., Maron, H., Michaeli, T., Chechik, G.:
Spanning the visual analogy space with a weight basis of lo-
ras (2026), https://arxiv.org/abs/2602.15727
2, 3

[24] Meral, T.H.S., Simsar, E., Tombari, F., Yanardag, P.: Clora:
A contrastive approach to compose multiple lora models
(2024) 2, 3

[25] Mokady, R., Hertz, A., Aberman, K., Pritch, Y., Cohen-Or,
D.: Null-text inversion for editing real images using guided
diffusion models. arXiv preprint arXiv:2211.09794 (2022) 2
[26] Ouyang, Z., Li, Z., Hou, Q.: K-lora: Unlocking training-
free fusion of any subject and style loras. arXiv preprint
arXiv:2502.18461 (2025) 2

[27] Poole, B., Jain, A., Barron, J.T., Mildenhall, B.: Dreamfu-
sion: Text-to-3d using 2d diffusion. In: International Con-
ference on Learning Representations (2023) 1, 2, 3

[28] Ramesh, A., Pavlov, P., Goh, G., Gray, S., Voss, C., Radford,
A., Chen, M., Sutskever, I.: Hierarchical text-conditional im-
age generation with clip latents (dall·e 2). In: arXiv preprint
arXiv:2204.06125 (2022) 1

[29] Rombach, R., Blattmann, A., Lorenz, D., Esser, P., Ommer,
B.: High-resolution image synthesis with latent diffusion
models. In: Proceedings of the IEEE/CVF Conference on
Computer Vision and Pattern Recognition. pp. 10684–10695
(2022) 1, 5

[30] Roy, A., Suin, M., Shah, K., Chellappa, R.: Multlfg:
Training-free multi-lora composition using frequency-
domain guidance. arXiv preprint arXiv:2505.20525 (2025)
3

[31] Ruiz, N., Li, Y., Jampani, V., Pritch, Y., Rubinstein, M.,
Aberman, K.: Dreambooth: Fine tuning text-to-image dif-
fusion models for subject-driven generation. In: Proceedings
of the IEEE/CVF Conference on Computer Vision and Pat-
tern Recognition. pp. 22500–22510 (2023) 1, 3

[32] Ruiz, N., Li, Y., Jampani, V., Wei, W., Hou, T., Pritch, Y.,
Wadhwa, N., Rubinstein, M., Aberman, K.: Hyperdream-

booth: Hypernetworks for fast personalization of text-to-
image models. In: Proceedings of the IEEE/CVF conference
on computer vision and pattern recognition. pp. 6527–6536
(2024) 3

[43] Zou, X., Shen, M., Bouganis, C.S., Zhao, Y.: Cached multi-
lora composition for multi-concept image generation. In:
13th International Conference on Learning Representations
(2025) 3

[33] Saharia, C., Chan, W., Saxena, S., Li, L., Whang, J., Den-
ton, E., Ghasemipour, K., et al.: Photorealistic text-to-image
diffusion models with deep language understanding. In: Ad-
vances in Neural Information Processing Systems (NeurIPS)
(2022) 1

[34] Schuhmann, C., Beaumont, R., Vencu, R., Gordon, C.,
Wightman, R., Cherti, M., Coombes, T., Katta, A., Mullis,
C., Wortsman, M., Schramowski, P., Crowson, K., Schmidt,
L., Kaczmarczyk, R., Jitsev, J.: Laion-5b: An open large-
scale dataset for training next generation image-text mod-
els. arXiv preprint arXiv:2210.08402 (2022), https://
arxiv.org/abs/2210.08402 1

[35] Shah, V., Ruiz, N., Cole, F., Lu, E., Lazebnik, S., Li, Y.,
Jampani, V.: Ziplora: Any subject in any style by effectively
merging loras. In: European Conference on Computer Vi-
sion. pp. 422–438. Springer (2024) 3

[36] Shenaj, D., Bohdal, O., Ozay, M., Zanuttigh, P., Michieli, U.:
LoRA.rar: Learning to Merge LoRAs via Hypernetworks
for Subject-Style Conditioned Image Generation (Dec 2024).
doi: 10.48550/arXiv.2412.05148, http://arxiv.org/
abs/2412.05148, arXiv:2412.05148 [cs] 3

[37] Simsar, E., Hofmann, T., Tombari, F., Yanardag, P.: Lor-
aclr: Contrastive adaptation for customization of diffusion
models. In: Proceedings of the Computer Vision and Pattern
Recognition Conference. pp. 13189–13198 (2025) 2
[38] Sohn, K., Ruiz, N., Lee, K., Chin, D.C., Blok, I., Chang, H.,
Barber, J., Jiang, L., Entis, G., Li, Y., et al.: Styledrop: text-
to-image generation in any style. In: Proceedings of the 37th
International Conference on Neural Information Processing
Systems. pp. 66860–66889 (2023) 3

[39] Song, Y., Sohl-Dickstein, J., Kingma, D.P., Kumar, A.,
Ermon, S., Poole, B.: Score-based generative modeling
through stochastic differential equations. In: International
Conference on Learning Representations (2021) 2

[40] Wang, S., Yu, Y., Zhang, Z., Zhang, Y., Cui, L., Jiang,
Z., Wang, Y., Guo, Y., Zhang, Z., Zhang, H., Gao, Y.,
Liang, K., Zhao, W.X., Wen, J.R.: Diffusiondb: A large-
scale prompt gallery dataset for text-to-image generative
models. arXiv preprint arXiv:2210.14896 (2022), https:
//arxiv.org/abs/2210.14896 1

[41] Zhong, M., Wang, S., Lu, Y., Jiao, Y., Ouyang, S., Yu, D.,
Han, J., Chen, W., et al.: Multi-lora composition for image
generation. In: Transactions on Machine Learning Research
(2024) 2, 3, 4, 5, 6

[42] Zhu, J., Chen, Y., Ding, M., Luo, P., Wang, L., Wang,
J.: MoLE: Enhancing Human-centric Text-to-image Dif-
fusion via Mixture of Low-rank Experts. In: Globerson,
A., Mackey, L., Belgrave, D., Fan, A., Paquet, U., Tom-
czak, J., Zhang, C. (eds.) Advances in Neural Informa-
tion Processing Systems. vol. 37, pp. 29354–29386. Cur-
ran Associates, Inc. (2024), https://proceedings.
neurips.cc/paper_files/paper/2024/file/
3415a8f8127d5b0ceb7fd321180b1954 - Paper -
Conference.pdf 3

A. Sensitivity Analysis

We conduct a sensitivity analysis of our method to the key
hyper-parameters defined in Sec. 4. For η, we evaluate the
core CDS optimisation objective on 1000 random images
from the InstructPix2Pix [1] dataset, allowing for a direct
comparison with baseline DDS. For patch size and sensitiv-
ity to temperature, we evaluate the full CDS framework on
the N = 2 − 3 anime subset of the ComposLoRA testbed.

A.1. Sensitivity to Regularisation

Figure 8. Sensitivity of the CDS objective to η. When the intended
semantic change is spatially small, the method is highly robust to
large η values.

We evaluate the effect of the hyperparameter η on the
performance of the CDS optimisation objective. Tab. 5 re-
ports CLIP and LPIPS scores across a wide range of η val-
ues. Overall, we observe an inverse relationship between
these metrics: a high CLIPScore indicates strong semantic
alignment with the target prompt, while a very low LPIPS
indicates minimal structural deviation from the source. Fig-
ure 8 further illustrates qualitative changes, showing that
large η values do not negatively affect the edit when the
targeted edit area is small (e.g., “add smile”), but they can
overly constrain the optimization and prevent edits over
larger spatial areas (e.g., “pine tree → palm tree”). As such,
the optimal strength of the regularisation is highly depen-
dent on the spatial footprint of the intended edit, with larger
transformations requiring a lower η and smaller, localized
edits remaining robust under strong regularisation. We ar-
gue that because this regularisation depends on the semantic
area of the edit rather than the base model’s variance sched-
ule, a simple user-guided parameter provides intuitive and
reliable control over the editing process.

Table 5. Sensitivity of the CDS objective to the η hyperparameter,
evaluated on InstructPix2Pix.

η
0.01
0.05
1
5
10

CLIP ↑
0.316 ± 0.040
0.308 ± 0.042
0.304 ± 0.042
0.299 ± 0.044
0.299 ± 0.044

LPIPS ↓
0.407 ± 0.151
0.100 ± 0.042
0.090 ± 0.047
0.079 ± 0.034
0.089 ± 0.035

finer local evaluation of concept confidence improves the
inclusion and isolation of specific semantic traits.

Table 6. Effect of patch size on a subset of the ComposLoRA
testbed. Although the method is relatively robust to patch size vari-
ations, a more localised approach (smaller patches) yields higher
CLIPScores.

N = 2

N = 3

2 × 2
4 × 4
8 × 8
16 × 16

0.340 ± 0.030
0.335 ± 0.029
0.329 ± 0.031
0.322 ± 0.029

0.361 ± 0.022
0.356 ± 0.022
0.349 ± 0.020
0.341 ± 0.022

Avg.

0.351
0.346
0.339
0.332

A.3. Sensitivity to Temperature

Finally, we analyse the temperature parameter τ , which
modulates the sharpness of the probability distribution dur-
ing the patch-wise dynamic weighting process. Tab. 7 in-
dicates that CDS is robust to large changes in τ ; while per-
formance does not collapse at higher temperatures, there is
a clear improvement in CLIPScore at lower temperatures,
indicating sharper spatial isolation and better concept inclu-
sion, similar to the findings for patch size.

Table 7. Effect of τ on a subset of the ComposLoRA testbed.
Lower temperatures positively improve CLIPScore by sharpening
concept isolation.

N = 2

N = 3

τ = 0.002
τ = 1

0.340 ± 0.030
0.329 ± 0.029

0.361 ± 0.022
0.359 ± 0.022

Avg.

0.351
0.344

A.2. Sensitivity to Patch Size

B. Qualitative Examples

We further assess how patch size affects performance using
a subset of the ComposLoRA testbed. Patch size controls
the spatial granularity of the dynamic concept weighting,
potentially impacting the method’s ability to capture and
preserve structural composition. Tab. 6 shows that smaller
patches generally yield better CLIP scores, suggesting that

In Figure 9 and 10, we observe several qualitative trends
that reinforce the motivations and findings presented in the
main paper. First, the source images—generated using
a na¨ıve text-only baseline—frequently omit key elements,
underscoring the necessity of LoRA-driven concept com-
position even in ostensibly simple scenarios, as discussed

Figure 9. Examples of multi-concept edits on the anime subset of the ComposLoRA testbed for various N .

in Sec. 6. However, when editing these scenes, CDS ex-
hibits the lowest degree of concept erasure: all intended ele-
ments are consistently retained or added in the final outputs,
aligning perfectly with the framework’s goal of preserving
identity throughout the editing process.

While all methods perform comparably for smaller com-
positions (e.g., N = 2), increasing the number of con-
cepts makes the spatial interference problem significantly
more challenging, which highlights our method’s advan-
tage. Specifically, we observe that Merge introduces cumu-
lative visual artefacts, whereas Switch progressively drops
concepts entirely as N grows.
In contrast, CDS remains
highly stable, maintaining coherent structural integrity and
concept fidelity even in demanding multi-LoRA scenarios.
This reflects the robustness of unifying a regularised distil-
lation objective with dynamic spatial concept weighting.

C. Qualitative Results

In addition to the aggregate results in Sec. 5.3, we provide
a breakdown of GPT-4V evaluation win rates separated by
the stylistic subsets of the ComposLoRA testbed in Fig-
ure 11. We also provide a detailed breakdown of the Image
Quality and Composition Quality scores for the two subsets
in Tab. 8.

D. GPT-4V Evaluation Interface

To complement our quantitative metrics and human studies,
we conduct a large-scale qualitative evaluation using GPT-
4V, following and adapting the methodology of [41]. Unlike
prior work focused on text-to-image generation, our task
involves evaluating zero-shot image editing quality. There-
fore, we modify the evaluation prompt to reflect the spe-
cific dual-goals of editing—namely, preserving structural
source content while achieving complex, concept-driven
target modifications.

For each test case, GPT-4V is presented with: (a) two
edited outputs (from our method and a baseline), and (b)
a structured description of the source composition and the
intended target composition.

GPT-4V is asked to evaluate the two edited images
across two dimensions: Image Quality (i.e., assessing visual
fidelity, absence of generative artefacts, and overall aes-
thetic) and Composition Quality (i.e., assessing how well
the edit reflects the intended multi-concept transformation
while preserving identity and structure).

Each pairwise comparison is conducted twice with the
image order reversed to mitigate positional bias. Scores are
averaged across both runs. The evaluation prompt is de-
tailed in Listing 1.

Figure 10. Examples of multi-concept edits on the reality subset of the ComposLoRA testbed for various N .

Table 8. Comparison of Concept Distillation Sampling (CDS) against previous LoRA-composition methods, evaluated using GPT-
4V. Our method consistently achieves the highest total Image and Composition Quality scores.

N = 2
Image Q. Composition Q.
7.83
8.42
8.21
8.46
7.46
7.94
8.85
8.89

N = 3
Image Q. Composition Q.
7.95
8.27
7.91
8.57
7.43
8.02
8.47
8.83

Merge
Switch
Composite
Ours

N = 2
Image Q. Composition Q.
7.94
7.56
8.37
8.74
8.65
8.75
8.81
8.87

N = 3
Image Q. Composition Q.
7.45
7.38
8.23
8.7
8.44
8.73
8.5
8.78

Merge
Switch
Composite
Ours

N = 4
Image Q. Composition Q.
7.59
8.62
6.97
8.74
6.94
7.94
7.86
8.88
(a) Anime Subset

N = 4
Image Q. Composition Q.
6.89
7.56
7.16
8.39
8.02
8.73
8.21
8.74
(b) Reality Subset

N = 5
Image Q. Composition Q.
6.35
8.23
6.6
8.69
6.02
7.84
7.15
8.87

Total
Image Q. Composition Q.
7.43
8.39
7.42
8.62
6.96
7.94
8.08
8.87

N = 5
Image Q. Composition Q.
6.5
7.33
7.0
8.1
7.9
8.67
8.11
8.85

Total
Image Q. Composition Q.
7.20
7.46
7.69
8.48
8.25
8.72
8.41
8.81

(a) Anime Subset.

(b) Reality Subset.

Figure 11. Comparison of our CDS framework against previ-
ous LoRA-composition methods, evaluated using GPT-4V. Our
method achieves consistently higher pairwise win rates across both
subsets.

Based on the above guidelines, help me to
conduct a step-by-step comparative
evaluation of the given images. The
scoring should follow two principles:

1. Please evaluate critically.
2. Try not to let the two models end in a

tie on both dimensions.

Listing 1. GPT-4V Evaluation Prompt

E. Human Evaluation

For the human qualitative evaluation, we asked three hu-
man experts to rank images produced by the four methods.
For each combination, we provide a set of reference images
and the output of the anonymised methods. Samples of the
instructions and survey, as shown to human experts, are pre-
sented below. Kendall’s coefficient of concordance [14] is
used as a metric of inter-annotator agreement for the rank-
ing, with a value of 0.68 showing substantial agreement.

I need assistance in evaluating image
editing methods. You will see two
images:

1. Edited image from Method 1
2. Edited image from Method 2

SOURCE COMPOSITION:
<source_elements>

TARGET COMPOSITION (what the edited images

should achieve):

<target_elements>

Please evaluate both edited images (Images

1 and 2) on the following two
dimensions:

1. IMAGE QUALITY (0-10, 0.5 increments):
- Deduct 3 points for each deformity (extra
limbs, distorted faces, incorrect

proportions)

- Deduct 2 points for noticeable issues
with texture, lighting, or color

- Deduct 1 point for minor flaws or

imperfections

- Additional deductions can be made for any
issues affecting the overall aesthetic
or clarity of the image.

2. COMPOSITION QUALITY (0-10, 0.5

increments):

- Deduct 3 points if any target element is

missing or incorrectly depicted
- Deduct 1 point for each missing feature

within an element

- Deduct 1 point for minor inconsistencies

or lack of harmony

- Additional deductions can be made for

compositions that lack coherence,
creativity, or realism.

Please format the evaluation as follows:

For Image 1:
[Explanation of evaluation]

For Image 2:
[Explanation of evaluation]

Scores:
Image 1: Composition Quality: [score]/10,

Image Quality: [score]/10

Image 2: Composition Quality: [score]/10,

Image Quality: [score]/10

Figure 12. Human Instructions for the Multi-Concept Editing task.

Figure 13. Example Human Evaluation Interface.

