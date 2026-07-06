Improving Tuning-Free Real Image Editing with Proximal Guidance

Ligong Han1 Song Wen1 Qi Chen2 Zhixing Zhang1 Kunpeng Song1 Mengwei Ren3
Ruijiang Gao4 Anastasis Stathopoulos4 Xiaoxiao He1 Yuxiao Chen1 Di Liu1

Qilong Zhangli1

Jindong Jiang1 Zhaoyang Xia1 Akash Srivastava5 Dimitris Metaxas1

1Rutgers University 2Laval University 3New York University 4UT Austin 5MIT-IBM AI Lab

3
2
0
2

l
u
J

6

]

V
C
.
s
c
[

3
v
4
1
4
5
0
.
6
0
3
2
:
v
i
X
r
a

Abstract

DDIM inversion has revealed the remarkable potential
of real image editing within diffusion-based methods. How-
ever, the accuracy of DDIM reconstruction degrades as
larger classifier-free guidance (CFG) scales being used for
enhanced editing. Null-text inversion (NTI) optimizes null
embeddings to align the reconstruction and inversion tra-
jectories with larger CFG scales, enabling real image edit-
ing with cross-attention control. Negative-prompt inver-
sion (NPI) further offers a training-free closed-form solu-
tion of NTI. However, it may introduce artifacts and is still
constrained by DDIM reconstruction quality. To overcome
these limitations, we propose proximal guidance and incor-
porate it to NPI with cross-attention control. We enhance
NPI with a regularization term and inversion guidance,
which reduces artifacts while capitalizing on its training-
free nature. Additionally, we extend the concepts to incor-
porate mutual self-attention control, enabling geometry and
layout alterations in the editing process. Our method pro-
vides an efficient and straightforward approach, effectively
addressing real image editing tasks with minimal computa-
tional overhead1.

1. Introduction

Diffusion-based methods have emerged as popular ap-
proaches for real image editing, with many of these meth-
ods utilizing DDIM inversion (a deterministic inversion
method proposed in Denoising Diffusion Implicit Mod-
els [55]). DDIM inversion is known to yield accurate recon-
structions when using null embeddings or source prompts
with a classifier-free guidance [27] (CFG) scale of 1. How-
ever, in order to achieve better editing capabilities, it is of-
ten necessary to use a CFG scale significantly larger than
1. Unfortunately, this scaling can lead to inaccurate re-
constructions of the source image, which hinders the edit-
ing quality. This phenomenon is also observed in prompt-

1Code: https://github.com/phymhan/prompt-to-prompt.

Figure 1. Proximal Negative-Prompt Inversion. A comparison
of editing quality between Null-text inversion (NTI), Negative-
prompt inversion (NPI), and our proposed method (ProxNPI). The
bottom row represents the time required for inversion. Our ap-
proach incorporates the fast inversion capability of NPI without
the need for test-time optimization, thereby incurring only mini-
mal additional cost during inference.

Figure 2. Negative-Prompt Inversion (“NPI”) is the exact closed-
form solution if we solve Null-text inversion (“NTI”) on the DDIM
reconstruction sequence {ˆzt}.

to-prompt [25] editing scenarios. To address this limita-
tion, Null-text inversion [38] (NTI) was introduced as a
solution. NTI employs pivotal inversion by optimizing
the null embedding(s), ensuring that the reconstruction tra-
jectory aligns with the inversion trajectory even under a
larger CFG scale. While NTI has a lightweight parame-
ter set, it requires per-image optimization, which can be
time-consuming. To eliminate the need for optimization in

1

Input ImageNull-Text InversionNegative-Prompt InversionOurs130s5s5sInversion time:“a cattigersitting next to a mirror”Prompt:𝑧!∗………𝑧#∗𝑧$∗𝑧%&#∗𝑧%∗𝑧̂%&#𝑧̂$𝑧̂#𝑧̂!𝑧̅!𝑧̅#𝑧̅$𝑧̅%&#DDIM inversionDDIM reconstructionnull-text inversion𝑧!∗𝑧̂!𝑧̅!optimizationclose-form solutionNTINPIInput ImageNTI reconstructionDDIM reconstructionEq (3)Eq (3)Eq (1)Eq (1) 
 
 
 
 
 
Figure 3. Illustration of a single inference step using classifier-free guidance (CFG) with a scale w = 2. All methods initially utilize DDIM
inversion [55] with the source prompt (and w = 1). During the inference process: (a) direct sampling is performed using the target prompt;
(b) the null embedding is replaced with the source prompt embedding; (c) a proximal gradient step is applied to the scaled noise difference
(ϵtar − ϵsrc) following step (b). Here, we are visualizing soft-thresholding with a threshold λ, which corresponds to L1 regularization on
˜ϵ. If all values are clamped to zero, resulting in ProxNPI reducing to DDIM reconstruction. Conversely, when all values are retained after
thresholding, ProxNPI reduces to NPI.

NTI, Negative-prompt inversion [37] (NPI) offers a closed-
form solution. By assuming equal predicted noises between
consecutive timesteps of the diffusion model, NPI elegantly
demonstrated that the solver of NTI is equivalent to the
source prompt embedding. However, NPI may occasionally
introduce artifacts due to its underlying assumptions.

Building upon the remarkable results of NPI, we enhance
it by incorporating a regularization term to improve the re-
construction of the source image. Moreover, we recognize
that NPI is still constrained by the reconstruction quality of
DDIM inversion, unable to correct errors introduced dur-
ing the reconstruction process. To overcome this, we intro-
duce a inversion guidance technique that performs one-step
gradient descent on the current latent, aligning it with the
inversion latents. The resulting algorithm offers a straight-
forward approach with negligible computational overhead.
Furthermore, as NTI and NPI are primarily designed
for Cross-Attention Control [25], which focuses on texture
and appearance changes, we extend our method to integrate
proximal guidance into the Mutual Self-Attention Control
framework [6]. This integration allows for geometry and
layout alterations in real image editing tasks. In summary,
our proposed method combines the benefits of NPI, inver-
sion guidance, and a regularization term to provide an ef-
fective and efficient optimization-free solution for real im-
age editing. We demonstrate its applications in NPI with
Cross-Attention Control and Mutual Self-Attention Con-
trol, showcasing its versatility and potential impact.

2. Related Work

Image generation with text guidance has been well-
explored in image synthesis field [1, 2, 10, 15, 17–23, 42,
44, 47, 48, 59, 66–68, 70, 75]. Recent development of text-
to-image (T2I) diffusion models [7, 16, 26, 41, 53, 55–58]
introduced new solutions to this task. In particular, T2I dif-
fusion models trained with large-scale image-caption pairs

have shown impressive generation ability [40, 46, 49, 51].
The development of large-scale T2I models provides a gi-
ant and flexible design space for image manipulation meth-
ods leveraging the pre-trained model. Recent works pro-
pose novel controlling mechanisms tailored for these T2I
models [3, 8, 12, 29, 30, 32, 33, 36, 63–65, 69, 71, 74].

Diffusion-based image editing. Many recent works fine-
tune the pre-trained T2I models with a few personalized im-
ages to keep the context information [9,31,34,43,52,54,72].
Wide design choices have been explored in this direction.
Textual-Inversion [11, 14, 62]-based methods propose fine-
tuning the text embedding. Dreambooth [50] fine-tunes the
[31] fine-tunes the cross-attention layers in
whole model.
the UNet of Stable-Diffusion model. These methods re-
quire hundreds of iterations at the fine-tuning stage to cap-
ture the identity information. For better efficiency, more
techniques [18, 28, 35, 39] are developed by reducing the
number of parameters optimized at fine-tuning stage. While
fine-tuning the pre-trained T2I model shows extraordinary
results, the test-time efficiency of these methods remains a
great challenge. SEGA [5] discovers that target concept can
be encoded using latent dimensions falling into the upper
and lower tail of the distribution.

Inversion-based image editing. DDIM inversion [55] is
widely adopted in editing tasks by deterministically en-
coding the original image into a latent noise that can be
accurately reconstructed. Leveraging pivotal inversion on
null-text embeddings, Null-text Inversion [38] improved the
identity preservation of the edit. However, all these methods
rely on optimization at test-time for accurate reconstruction.
Negative-prompt inversion (NPI) [37] further avoided the
computation cost for the optimization while achieves com-
petitive results as null-text inversion. One can also interpret
NPI as performing Delta Denoising Score (DDS) [24] on
the same noisy image.

2

𝜖!"#𝜖$%"𝜖&'((𝜖!"#𝜖$%"𝜖̃𝜖̃𝜖!"#(a) DDIM Inversion(b) Negative-Prompt Inversion(c) Proximal Negative-PromptInversion𝜖̃projection𝑤⋅𝜆𝜖!"#𝜖$#%𝜖&'((𝜆𝜖̃Predicted noiseNullSourceTargetCFGThreshold𝑤⋅	𝜆𝜖$%"𝑤CFG scaleAlgorithm 1 Proximal Negative-Prompt Inversion
Input: Given source original sample z0, source condition
C, target condition C ′, denoising model ϵθ, proximal
function proxλ(·).

1: ¯zT = DDIMInvert(z0, C, w = 1)
2: ˜zT = ¯zT
3: for t = T to 1 do
4:
5:
6:
7: M = |˜ϵtar − ˜ϵsrc| ≤ λ

˜ϵsrc = ϵθ(˜zt, t, C)
˜ϵtar = ϵθ(˜zt, t, C ′)
˜ϵ = ˜ϵsrc + w · proxλ(˜ϵtar − ˜ϵsrc)

8:

9:
10:
11:

(cid:113) 1
˜zt −
αt
αt−1 ˜z0 +

˜z0 = 1√
αt
√
˜zt−1 =
if inversion guidance and t < Tinv then
˜zt−1 = ˜zt−1 − ηM ⊙ (˜zt−1 − z∗
t−1)

1 − αt−1˜ϵ

− 1˜ϵ
√

end if
12:
13: end for
14: return ˜z0

Figure 4. Applying Negative Prompt Inversion (NPI) to Mutual
Self-Attention Control (MasaCtrl [6]). Directly applying NPI
to MasaCtrl by substituting the null embedding with the source
prompt embedding leads to the presence of strange artifacts (la-
beled as “NPI w/ MasaCtrl”). In our approach, we solely replace
the null embedding with the source prompt in the DDIM recon-
struction branch.

3. Method

3.1. Background

DDIM inversion. DDIM is a widely used deterministic
sampling (if chosen to be) of DDPM. While DDPM follows
a stochastic differential equation (SDE) process, DDIM cor-
responds to its ordinary differential equation (ODE) coun-
terpart. The reverse DDIM process can be written as

zt−1 =

√
αt−1√
αt

√

αt−1

zt+

(cid:32)(cid:115)

(1)

1
αt−1

− 1 −

(cid:114) 1
αt

(cid:33)

− 1

ϵθ(zt, t, C),

Eq. (1), we have

zt =

√

√

αt
αt−1

zt−1+

(2)

√

αt

(cid:32)(cid:114) 1
αt

− 1 −

(cid:115)

1
αt−1

(cid:33)

− 1

ϵθ(zt, t, C).

Note that zt appears at both sides. A common technique
is to approximate ϵθ(zt, t, C) with ϵθ(zt−1, t − 1, C), such
that the inversion process can be solved by Euler method.
Then, denote the sequence of latent variables from z0 via
DDIM inversion as {z∗

t=1, we have

t }T

z∗
t =

√

√

αt
αt−1

z∗
t−1+

(3)

√

αt

(cid:32)(cid:114) 1
αt

− 1 −

(cid:115)

1
αt−1

(cid:33)

− 1

ϵθ(z∗

t−1, t − 1, C).

Null-text inversion. Using the classifier-free guidance
(CFG [27]), the noise is estimated by

˜ϵθ(zt, t, C, ∅) = wϵθ(zt, t, C) + (1 − w)ϵθ(zt, t, ∅)

(4)

If w > 1, the accumulated error on DDIM inversion will af-
fect reconstruction accuracy. To address the problem, null-
text inversion [38] (NTI) optimizes a set of per-timestep
null-text embeddings {∅t} to track the DDIM inversion tra-
jectory even under a large w. It first computes {z∗
t=1 us-
ing DDIM inversion with w = 1. Then, after initializing
¯zT = z∗
T , null-text inversion solves ∅t by performing the
following optimizations for t = T, . . . , 1:

t }T

||zt−1( ¯zt, ∅t, C) − z∗

t−1||2
2.

min
∅t

(5)

Negative-prompt inversion (NPI [37]) overcomes the lim-
itation of per-image optimization in null-text inversion by
providing a closed-form solution, ∅t = C, with minimal
approximation. NPI validates this solution through induc-
t hold for timestep t, they
tion:
also hold for timestep t − 1, by assuming ϵθ(z∗
t , t, C) ≈
ϵθ(z∗
t−1, t − 1, C). We can verify that with ∅t = C, NPI
reconstruction with w > 1 recovers the DDIM reconstruc-
tion,

if ∅t = C and ¯zt = z∗

˜ϵθ(zt, t, C, C) = wϵθ(zt, t, C) + (1 − w)ϵθ(zt, t, C)

= ϵθ(zt, t, C).

(6)

In fact, as demonstrated in Fig. 2 and the subsequent re-
mark, NPI provides an exact solution without any approx-
imation when tracking the DDIM reconstruction trajectory
instead of the inversion trajectory:

where C is the given conditioning. To invert the given
image, the latent variables can be estimated by reversing
the above discrete ODE sampling process. By rearranging

inversion is the exact
Remark 3.1. Negative-prompt
closed-form solution if we solve null-text inversion opti-
mizations to track the DDIM reconstruction trajectory {ˆzt}.

3

Input ImageNPI w/o MasaCtrlNPI w/ MasaCtrlMasaCtrlProxMasaCtrl (Ours)“a sitting jumping cat”Figure 5. Qualitative comparisons of inversion methods. The figure showcases qualitative comparisons among Null-text inversion
(NTI) [38], Negative-prompt inversion (NPI) [37], and our proposed method (ProxNPI). Each row demonstrates the reconstruction results
(columns 2-4) and editing results (columns 5-7) for the respective methods. Inversion guidance is employed to address minor errors in
DDIM reconstruction. Errors or artifacts are marked using red circles or boxes. The comparisons highlight instances where NPI fails to
retain specific image details (a), both NTI and NPI introduce undesired changes (b), the inversion guidance aids in recovering missing
details (c), our method exhibits better background preservation (d), and NTI/NPI exhibit reconstruction errors (e).

3.2. Proximal Negative-Prompt Inversion

Negative-prompt inversion provides an elegant closed-
inverted null-
form solution for computing null-text
embeddings, ∅t = C. This solution intuitively aligns with
the DDIM reconstruction process. Fig. 3 illustrates a sin-
gle inference step using classifier-free guidance (CFG) with
a scale parameter w = 2.
Initially, all methods employ
DDIM inversion [55] with the source prompt (and w = 1).
In Fig. 3(a), we depict a baseline approach where direct
sampling is performed using the target prompt. Fig. 3(b)

demonstrates the inference step of negative-prompt inver-
sion, where CFG amplifies the editing direction of (˜ϵtar −
˜ϵsrc).
Intuitively, when the target prompt is close to the
source prompt, the inference trajectory for editing should
closely resemble the DDIM reconstruction trajectory.
In
fact, when the target condition C ′ = C, negative-prompt
inversion exactly recovers DDIM reconstruction. How-
ever, we observe that negative-prompt inversion occasion-
ally over-amplifies the editing direction (˜ϵtar − ˜ϵsrc). To
address this, we propose the addition of an extra loss term

4

Input ImageNull-TextEditingNegative-PromptEditingOursEditing(a)(b)(c)(d)(e)“a cat sitting next to a mirror”“a Lego cat toy sitting next to a mirror”“orange van with surfboards on top”“orange van with surfboards flowers on top”“meat balls on white plate”“meat balls sushi on white plate”“a woman with blue hair”“a woman storm-trooper with blue hair”“A cat sitting on a wooden chair”“A cat dog sitting on a wooden chair”OursReconstructionNull-Text ReconstructionNegative-Prompt ReconstructionFigure 6. Additional visual editing results. More visual editing results for our method are presented, along with their corresponding
prompts. Inversion guidance is applied for examples (c), (e), (f), and (g) due to imperfect DDIM reconstructions in these cases.

that encourages the CFG noise ˜ϵ to align with ˜ϵsrc.

solver takes the form of a soft-thresholding function,

To accomplish this, we draw inspiration from the prox-
imal gradient method [13, 60] and introduce a regulariza-
tion term to constrain (˜ϵtar − ˜ϵsrc). This regularization is
achieved through the use of a proximal function,

proxλ,Lp

(x) = argmin

z

1
2

∥z − x∥2

2 + λ∥z∥p.

(7)

[proxλ,L1

(x)]i = [Sλ(x)]i =






xi − λ if xi > λ

0

if −λ ≤ xi ≤ λ

xi + λ if xi < −λ

(8)

with [ · ]i denoting the i-th component.
if p = 0 (repre-
senting L0 regularization), the solver takes the form of a
hard-thresholding function,

[proxλ,L0

(x)]i =

(cid:26) xi
0

|xi| >
if
otherwise.

√

2λ

(9)

which encourages desired properties in the editing process.
When p = 1 (corresponding to L1 regularization), the

Since the value range of (˜ϵtar −˜ϵsrc) does not follow a stan-
dard Gaussian distribution, we employ a dynamic threshold

5

Input ImageOurs ReconstructionOurs Editing(a)“a silver cat sculpture sitting next to a mirror”Input ImageOurs ReconstructionOurs Editing(b)“drawing of tulip lion on the coffee”(c)“white plate with fruits pizza on it”(d)“a plate with steak salmon on it”(e)“A yellow crochet bird stands perched on a tree branch”(f)“two origami birds sitting on a branch”(g)“white tiger cat on brown ground”(h)“black and white cat dog on floor”Figure 7. Enhancing MasaCtrl [6] with Proximal Guidance. Our proposed proximal guidance offers improvements in cases where
MasaCtrl exhibits instability or introduces undesired changes that users wish to retain. MasaCtrl may introduce slight color shifts in the
main subject(s) or background, as depicted in (a), (b), (c), and (f). However, with proximal guidance, the background and intended details
are better preserved. For instance, in (a), the two steel bowls at the bottom and the person holding a phone at the right edge; in (b), the
fence on the upper right and the dog’s mouth; in (c), the reins on the horse’s head; and in (d), the cup and vase in the background.

rather than a fixed one by selecting a quantile of the abso-
lute values |˜ϵtar − ˜ϵsrc|. It is worth noting that when using
hard thresholding with quantile thresholds, this approach is
similar to SEGA [5]. Fig. 3(c) provides a visualization of
a 2-D case when soft-thresholding is employed. If all val-
ues are clamped to zero, our method reduces to DDIM re-
construction. Conversely, when all values are retained after
thresholding, our method simplifies to negative-prompt in-
version.

Inversion guidance. As discussed previously, NPI is still
upper-bounded by the quality of DDIM reconstruction.
Even if ˜ϵ converges to ϵsrc, it cannot correct errors in cases
where DDIM reconstruction is imperfect. On the other
hand, NTI tracks the DDIM inversion trajectory and thus
does not have such limitation. This motivates us to in-
troduce a inversion guidance by performing a single step
of gradient descent on the current latent ˜zt−1, aiming to
align it with the inversion latent z∗
t−1. This gradient de-
scent step is applied only to the “unedited” region iden-
tified by the mask M = |˜ϵtar − ˜ϵsrc| ≤ λ, where we

reuse the notation λ to represent the threshold value. By
choosing a step size η, the update can be expressed as
˜zt−1 ← ˜zt−1 − ηM ⊙ (˜zt−1 − z∗
t−1), where η = 1 corre-
sponds to a complete replacement. The complete algorithm
is outlined in Algorithm 1. The algorithm can be thought
of as an ADMM [4] type of method that solves NTI on the
DDIM inversion trajectory:

||zt−1( ¯zt, ∅t, C) − ˆzt−1||2
2

s.t.

ˆzt−1 = z∗

t−1 (10)

min
∅t

where the objective is solved by NPI (see Remark 3.1) and
the constraint is enforced by inversion guidance.

3.3. Proximal Mutual Self-Attention Control

Both NTI and NPI are designed to be used with Cross-
Attention Control (or Prompt-to-Prompt [25]) for real im-
age editing. While Cross-Attention Control primarily fo-
cuses on changing the texture or appearance of a subject, re-
cent methods have explored self-attention controlling mech-
anisms for manipulating geometry or layout [6, 45, 61, 73].
MasaCtrl [6] proposes a Mutual Self-Attention Control

6

Input ImageMasaCtrlProxMasaCtrl (Ours)(a)“Two kissing parrots sitting on a stick …, city street background”Input ImageMasaCtrlProxMasaCtrl (Ours)(b)“a dog holding a flower in mouth, standing in front of fence”(c)“a horse jumping”(d)“a round square cake”(e)“a person raising hand”(f)“photo of a statue, side view”Figure 9. Editing texture and pose. Sequentially applying
Prompt-to-Prompt and MasaCtrl (first row) or in the reverse or-
der (second row) to edit both texture and pose.

reconstruction branch while retaining the null embedding in
the synthesis branch:

ˆϵ = ˆϵsrc + 1 · (ˆϵsrc − ˆϵsrc),
˜ϵ = ˜ϵnull + w · proxλ(˜ϵtar − ˜ϵnull).

[reconstruction]

[synthesis]

(11)

Here, we introduce proximal guidance to the term (˜ϵtar −
˜ϵnull). During model forward passes, the MasaCtrl mech-
anism forces both ˜ϵnull and ˜ϵtar to query features from
ˆϵsrc (in the original MasaCtrl, the unconditional part ˜ϵnull
queries from ˆϵnull in the reconstruction branch). By setting
λ to the 100% quantile, ˜ϵ converges to ˜ϵnull ≈ ˆϵsrc, de-
grading to a DDIM reconstruction. Hence, similar to Prox-
NPI, the introduced proximal guidance here also controls
the proximity of the synthesized image to the source image.

4. Experiment

4.1. Cross-Attention Control

In this section, we present qualitative comparisons
among Null-text inversion (NTI) [38], Negative-prompt in-
version (NPI) [37], and our proposed method (ProxNPI),
as illustrated in Fig. 5. Each row in the figure showcases
the reconstruction results (columns 2-4) and editing results
(columns 5-7) for each method. It is worth noting that NPI
reconstruction is equivalent to DDIM reconstruction [55],
as discussed previously. For examples (c-e) in Fig. 5, we
utilize inversion guidance since DDIM reconstruction still
introduces minor errors. These errors or artifacts are high-
lighted using red circles or boxes.

In Fig. 5, we observe that NPI fails to retain the shower
head in the mirror (a), while both NTI and NPI alter the

Figure 8. Qualitative Comparison of Prompt-to-Prompt [25]
and MasaCtrl [6]. Column 2 presents the editing results obtained
using NPI + Cross-Attention Control (“Prompt-to-Prompt”), while
column 3 displays the editing results of MasaCtrl with proximal
guidance (“ProxMasaCtrl”). As anticipated, Prompt-to-Prompt,
which is not specifically designed for shape or geometry changes,
exhibits limited editing capabilities, as demonstrated in (a) and (b).
In (c), Prompt-to-Prompt introduces a new texture on the cake that
is absent in the input image, while (Prox-)MasaCtrl “recycles” the
original texture.

mechanism that queries image content from the source in-
In this section, we aim to integrate proximal
put image.
guidance into the MasaCtrl framework.

Although NTI/NPI and MasaCtrl operate through dif-
ferent mechanisms, they share the same goal of preserv-
Initially, we
ing specific content from the source image.
observe that directly incorporating NPI with MasaCtrl by
substituting the null embedding with the source prompt em-
bedding can lead to artifacts. This occurs because, without
any cross-attention or self-attention control, this is equiv-
alent to setting the source prompt as negative prompt. As
illustrated in an example in Fig. 4, using the source prompt
as the negative prompt (“NPI w/o MasaCtrl”) generates a
jumping person unrelated to the source image. When com-
bined with MasaCtrl (“NPI w/ MasaCtrl”), the model is
compelled to query cat features to render the same jump-
ing person. Therefore, we propose using NPI solely in the

7

Input ImagePrompt-to-PromptProxMasaCtrl (Ours)(a)“Two kissing parrots sitting on a stick …, city street background”(b)“a horse jumping”(c)“a round square cake ”“Two parrots sitting on a stick, city-street background”Input ImagePrompt-to-PromptMasaCtrlMasaCtrlPrompt-to-Prompt“… parrotsjays…”“… kissingjays …”“… parrotsjays…”“… kissingparrots …”Figure 10. Ablation study of thresholds. The figure shows visual results obtained by varying the threshold λ from the 60% to 95%
quantiles of the absolute noise difference. The first row represents the impact of hard-thresholding (L0), while the second and third rows
show the effects of soft-thresholding (L1). Soft-thresholding induces less noticeable changes in the edited images compared to hard-
thresholding, aligning with our expectations. Alternatively, increasing the CFG scale, such as with w = 15, can enhance the prominence
of the target attribute, although it may introduce an intensified contrast ratio and shifted color tone.

inversion guidance is employed for examples (c), (e), (f),
and (g) due to imperfections in DDIM reconstructions for
these specific cases.

4.2. Mutual Self-Attention Control

We conducted qualitative comparisons between MasaC-
trl [6] and our proposed ProxMasaCtrl, as shown in Fig. 7.
Our ProxMasaCtrl incorporates proximal guidance to ad-
dress the issues of instability and undesired changes oc-
casionally observed with MasaCtrl. As shown, MasaCtrl
can introduce slight color shifts in the main subject(s) and
background, as demonstrated in examples (a), (b), (c), and
(f). However, with proximal guidance, we achieve better
preservation of the background and intended details. For in-
stance, in example (a), the two steel bowls at the bottom and
the person holding a phone at the right edge are preserved.
Similarly, in example (b), the fence on the upper right and
the dog’s mouth are retained with improved fidelity. Addi-
tionally, in example (c), the reins on the horse’s head are
better maintained, and in example (d), the cup and vase in
the background are better preserved.
Comparing with Prompt-to-Prompt. As mentioned ear-
lier, Prompt-to-Prompt [25] is designed to alter the texture
of a subject, whereas Mutual Self-Attention Control [6] tar-
gets geometry and layout modifications. Fig. 8 shows a
visual comparison between these two attention controlling
mechanisms for geometry editing. This comparison aims
to illustrate their respective behaviors rather than establish
the superiority of one over the other. Notably, in Fig. 8(c),

Figure 11. Ablation study of inversion guidance. The figure
shows visual results obtained by varying the stepsize of perform-
ing inversion guidance η from the 0.1 to 1. The threshold is set to
the 70% quantile and hard-thresholding is used.

In (c), both NTI and
leaves on the tree to flowers (b).
NPI exhibit imperfect reconstruction of the input image,
whereas the missing detail is recovered through the inver-
sion guidance incorporated in our method. Additionally, in
(d), NPI introduces reconstruction errors, while our method
demonstrates superior preservation of the background in
edited images compared to NTI and NPI. Lastly, in (e), both
NTI and NPI display reconstruction errors on the chair.
Additional visual results. We present more visual editing
results in Fig. 6, along with the corresponding prompts pro-
vided underneath the images. Among the eight examples,

8

Input ImageQuantile = 0.6Quantile = 0.7Quantile = 0.8Quantile = 0.9Quantile = 0.95L0 (hard)L1 (soft)𝑤=7.5𝑤=15Prompt: “black and white cat robot on floor”“black and white cat on floor”Input Image𝜂=0.1𝜂=0.2𝜂=0.5𝜂=1𝑇!"#=400𝑇!"#=600Prompt: “three white dimsum sushi on brown bowl”“three white dimsum on brown bowl”𝑇!"#=1000Figure 12. MasaCtrl feature injection ablation. We ablate different feature injection strategies in MasaCtrl by varying the α parameter
(in the synthesis branch) and querying different feature sets (“source”, “joint”, “none”). For all α we use Csrc in reconstruction branch. In
the above example, we find that using “joint” or “none” for the unconditional noise improves results.

Prompt-to-Prompt introduces a new texture on the cake, re-
sembling its cross-section that deviates from the source im-
age, while MasaCtrl preserves the original appearance. Ad-
ditionally, Prompt-to-Prompt confines the rendered cake to
a square shape within the cross-attention map of the origi-
nal round cake, whereas MasaCtrl allows rendering outside
the boundaries of the original cake. Note that the base of
the cake is also changed to square.
Simultaneous texture and geometry editing. We extend
our approach by sequentially applying ProxNPI and Prox-
MasaCtrl to enable simultaneous editing of both texture and
geometry, as shown in Fig. 9. While this represents a pre-
liminary exploration, we leave a more effective integration
of these two controlling mechanisms for future research.

4.3. Ablations

Thresholding. In Fig. 10 we present visual results obtained
by setting the threshold λ to the 60%, 70%, ..., 95% quan-
tiles of the absolute values of the noise difference. The first
row illustrates the case of hard-thresholding (labeled as L0),
while the second and third rows display the case of soft-
thresholding (labeled as L1). As anticipated, we observe
that soft-thresholding tends to introduce fewer changes to
the edited images compared to hard-thresholding. Alter-
natively, we can increase the CFG scale, such as using
w = 15, to enhance the prominence of the target attribute.
However, this approach may lead to an amplified contrast
ratio and shifted color tone. We empirically find using hard-
thresholding with quantile 0.7 usually gives good results.
Inversion guidance. In Fig. 11 we present visual results ob-
tained by varying the stepsize η for the inversion guidance,
applied when t < Tinv. As observed, when the guidance
strength η and Tinv are small, the reconstruction of chop-

sticks is incomplete, and the pattern on the bowl is missing.
We empirically find that setting Tinv ≥ 600 and η ≥ 0.2
generally yields satisfactory results.

MasaCtrl ablation.
In Fig. 12, we conduct ablations of
different mutual self-attention feature injection strategies in
MasaCtrl. The synthesis branch utilizes the “null embed-
ding” denoted as C = interp(α, Csrc, Cnull), where the de-
fault setting uses the original null embedding with α = 1.
We explore the visual effects by varying α and querying dif-
ferent feature sets, including “source” (the default strategy),
“joint” (querying from both branches), and “none” (no fea-
ture injection). While α = 1 with “source” generally pro-
duces good results for both unconditional and conditional
noises, we observe that using “joint” or “none” for the un-
conditional noise occasionally improves the outcomes.

5. Discussion and Conclusion

In this paper, we introduced proximal guidance, a ver-
satile technique for enhancing diffusion-based tuning-free
real image editing. We applied this technique to two concur-
rent frameworks: Negative-prompt inversion (NPI) and Mu-
tual Self-Attention Control. The resulting algorithms, Prox-
NPI and ProxMasaCtrl, addressed limitations and achieved
high-quality editing while maintaining computational effi-
ciency. However, there are still considerations, as the per-
formance of proximal guidance can be sensitive to hyper-
parameters. Exploring heuristics or automated methods for
parameter selection could enhance the usability and gener-
alizability of the proposed method. Our work demonstrates
the potential of proximal guidance and opens avenues for
further research in tuning-free real image editing.

9

Cond: SourceCond: JointCond: NoneUncond: SourceUncond: JointUncond: NoneCond: SourceCond: JointCond: NoneCond: SourceCond: JointCond: None𝛼=0 (Source prompt embedding)𝛼=0.5𝛼=1 (Null embedding)References

[1] Rameen Abdal, Peihao Zhu, John Femiani, Niloy Mitra, and
Peter Wonka. Clip2stylegan: Unsupervised extraction of
stylegan edit directions. In ACM SIGGRAPH 2022 Confer-
ence Proceedings, pages 1–9, 2022. 2

[2] Rameen Abdal, Peihao Zhu, Niloy J Mitra, and Peter Wonka.
Styleflow: Attribute-conditioned exploration of stylegan-
generated images using conditional continuous normalizing
flows. ACM Transactions on Graphics (ToG), 40(3):1–21,
2021. 2

[3] Omri Avrahami, Kfir Aberman, Ohad Fried, Daniel Cohen-
Break-a-scene: Extracting
arXiv preprint

Or, and Dani Lischinski.
multiple concepts from a single image.
arXiv:2305.16311, 2023. 2

[4] Stephen Boyd, Neal Parikh, Eric Chu, Borja Peleato,
Jonathan Eckstein, et al. Distributed optimization and sta-
tistical learning via the alternating direction method of mul-
tipliers. Foundations and Trends® in Machine learning,
3(1):1–122, 2011. 6

[5] Manuel Brack, Felix Friedrich, Dominik Hintersdorf, Lukas
Struppek, Patrick Schramowski, and Kristian Kersting. Sega:
arXiv
Instructing diffusion using semantic dimensions.
preprint arXiv:2301.12247, 2023. 2, 6

[6] Mingdeng Cao, Xintao Wang, Zhongang Qi, Ying Shan, Xi-
aohu Qie, and Yinqiang Zheng. Masactrl: Tuning-free mu-
tual self-attention control for consistent image synthesis and
editing. arXiv preprint arXiv:2304.08465, 2023. 2, 3, 6, 7, 8
[7] Huiwen Chang, Han Zhang, Jarred Barber, AJ Maschinot,
Jose Lezama, Lu Jiang, Ming-Hsuan Yang, Kevin Mur-
phy, William T Freeman, Michael Rubinstein, et al. Muse:
Text-to-image generation via masked generative transform-
ers. arXiv preprint arXiv:2301.00704, 2023. 2

[8] Hila Chefer, Oran Lang, Mor Geva, Volodymyr Polosukhin,
Assaf Shocher, Michal Irani, Inbar Mosseri, and Lior Wolf.
The hidden language of diffusion models. arXiv preprint
arXiv:2306.00966, 2023. 2

[9] Hong Chen, Yipeng Zhang, Xin Wang, Xuguang Duan,
Yuwei Zhou, and Wenwu Zhu. Disenbooth:
Identity-
preserving disentangled tuning for subject-driven text-to-
image generation, 2023. 2

[10] Yuxiao Chen, Jianbo Yuan, Yu Tian, Shijie Geng, Xinyu Li,
Ding Zhou, Dimitris N. Metaxas, and Hongxia Yang. Revis-
iting multimodal representation in contrastive learning: from
patch and token embeddings to finite discrete tokens. In Pro-
ceedings of the IEEE/CVF Conference on Computer Vision
and Pattern Recognition, 2023. 2

[11] Giannis Daras and Alexandros G Dimakis. Multiresolution
textual inversion. arXiv preprint arXiv:2211.17115, 2022. 2
[12] Raman Dutt, Linus Ericsson, Pedro Sanchez, Sotirios A
Tsaftaris, and Timothy Hospedales. Parameter-efficient fine-
tuning for medical image analysis: The missed opportunity.
arXiv preprint arXiv:2305.08252, 2023. 2

[13] Jeffrey A. Fessler.

Lecture notes on proximal meth-
ods. https://web.eecs.umich.edu/˜fessler/
course/598/l/n-05-prox.pdf, 2021. 5

[14] Rinon Gal, Yuval Alaluf, Yuval Atzmon, Or Patash-
nik, Amit H Bermano, Gal Chechik, and Daniel Cohen-

Or. An image is worth one word: Personalizing text-to-
image generation using textual inversion. arXiv preprint
arXiv:2208.01618, 2022. 2

[15] Shijie Geng, Jianbo Yuan, Yu Tian, Yuxiao Chen, and
Yongfeng Zhang. Hiclip: Contrastive language-image pre-
arXiv preprint
training with hierarchy-aware attention.
arXiv:2303.02995, 2023. 2

[16] Shuyang Gu, Dong Chen, Jianmin Bao, Fang Wen, Bo
Zhang, Dongdong Chen, Lu Yuan, and Baining Guo. Vec-
tor quantized diffusion model for text-to-image synthesis. In
Proceedings of the IEEE/CVF Conference on Computer Vi-
sion and Pattern Recognition, pages 10696–10706, 2022. 2
[17] Ligong Han, Ruijiang Gao, Mun Kim, Xin Tao, Bo Liu, and
Dimitris Metaxas. Robust conditional gan from uncertainty-
In Proceedings of the AAAI
aware pairwise comparisons.
Conference on Artificial Intelligence, volume 34, pages
10909–10916, 2020. 2

[18] Ligong Han, Yinxiao Li, Han Zhang, Peyman Milanfar,
Dimitris Metaxas, and Feng Yang. Svdiff: Compact pa-
arXiv preprint
rameter space for diffusion fine-tuning.
arXiv:2303.11305, 2023. 2

[19] Ligong Han, Martin Renqiang Min, Anastasis Stathopou-
los, Yu Tian, Ruijiang Gao, Asim Kadav, and Dimitris N
Metaxas. Dual projection generative adversarial networks
In Proceedings of the
for conditional image generation.
IEEE/CVF International Conference on Computer Vision,
pages 14438–14447, 2021. 2

[20] Ligong Han, Sri Harsha Musunuri, Martin Renqiang Min,
Ruijiang Gao, Yu Tian, and Dimitris Metaxas. Ae-stylegan:
Improved training of style-based auto-encoders. In Proceed-
ings of the IEEE/CVF Winter Conference on Applications of
Computer Vision, pages 3134–3143, 2022. 2

[21] Ligong Han, Jian Ren, Hsin-Ying Lee, Francesco Barbi-
eri, Kyle Olszewski, Shervin Minaee, Dimitris Metaxas, and
Sergey Tulyakov. Show me what and tell me how: Video
In Proceedings of
synthesis via multimodal conditioning.
the IEEE/CVF Conference on Computer Vision and Pattern
Recognition, pages 3615–3625, 2022. 2

[22] Ligong Han, Anastasis Stathopoulos, Tao Xue, and Dimitris
Metaxas. Unbiased auxiliary classifier gans with mine. arXiv
preprint arXiv:2006.07567, 2020. 2

[23] Erik H¨ark¨onen, Aaron Hertzmann, Jaakko Lehtinen, and
Sylvain Paris. Ganspace: Discovering interpretable gan con-
trols. Advances in Neural Information Processing Systems,
33:9841–9850, 2020. 2

[24] Amir Hertz, Kfir Aberman, and Daniel Cohen-Or. Delta de-
noising score. arXiv preprint arXiv:2304.07090, 2023. 2
[25] Amir Hertz, Ron Mokady, Jay Tenenbaum, Kfir Aberman,
Yael Pritch, and Daniel Cohen-Or. Prompt-to-prompt im-
arXiv preprint
age editing with cross attention control.
arXiv:2208.01626, 2022. 1, 2, 6, 7, 8

[26] Jonathan Ho, Ajay Jain, and Pieter Abbeel. Denoising diffu-
sion probabilistic models. Advances in Neural Information
Processing Systems, 33:6840–6851, 2020. 2

[27] Jonathan Ho and Tim Salimans. Classifier-free diffusion
guidance. In NeurIPS 2021 Workshop on Deep Generative
Models and Downstream Applications, 2021. 1, 3

10

[28] Edward J Hu, Yelong Shen, Phillip Wallis, Zeyuan Allen-
Zhu, Yuanzhi Li, Shean Wang, Lu Wang, and Weizhu Chen.
Lora: Low-rank adaptation of large language models. arXiv
preprint arXiv:2106.09685, 2021. 2

[29] Yihao Huang, Qing Guo, and Felix Juefei-Xu. Zero-day
backdoor attack against text-to-image diffusion models via
personalization. arXiv preprint arXiv:2305.10701, 2023. 2

[30] Ruixiang Jiang, Can Wang, Jingbo Zhang, Menglei Chai,
Mingming He, Dongdong Chen, and Jing Liao. Avatar-
craft: Transforming text into neural human avatars with
arXiv preprint
parameterized shape and pose control.
arXiv:2303.17606, 2023. 2

[31] Nupur Kumari, Bingliang Zhang, Richard Zhang, Eli
Shechtman, and Jun-Yan Zhu. Multi-concept customization
of text-to-image diffusion. Proceedings of the IEEE/CVF
Conference on Computer Vision and Pattern Recognition
(CVPR), 2023. 2

[32] Seung Hyun Lee, Sieun Kim, Innfarn Yoo, Feng Yang,
Donghyeon Cho, Youngseo Kim, Huiwen Chang, Jinkyu
Kim, and Sangpil Kim. Soundini: Sound-guided diffusion
for natural video editing. arXiv preprint arXiv:2304.06818,
2023. 2

[33] Pengzhi Li, QInxuan Huang, Yikang Ding, and Zhiheng Li.
Layerdiffusion: Layered controlled image editing with dif-
fusion models. arXiv preprint arXiv:2305.18676, 2023. 2

[34] Senmao Li, Joost van de Weijer, Taihang Hu, Fahad Shahbaz
Khan, Qibin Hou, Yaxing Wang, and Jian Yang. Styledif-
fusion: Prompt-embedding inversion for text-based editing.
arXiv preprint arXiv:2303.15649, 2023. 2

[35] Yuheng Li, Haotian Liu, Qingyang Wu, Fangzhou Mu, Jian-
wei Yang, Jianfeng Gao, Chunyuan Li, and Yong Jae Lee.
Gligen: Open-set grounded text-to-image generation. arXiv
preprint arXiv:2301.07093, 2023. 2

[36] Yanyu Li, Huan Wang, Qing Jin, Ju Hu, Pavlo Chemerys,
Yun Fu, Yanzhi Wang, Sergey Tulyakov, and Jian Ren. Snap-
fusion: Text-to-image diffusion model on mobile devices
within two seconds. arXiv preprint arXiv:2306.00980, 2023.
2

[37] Daiki Miyake, Akihiro Iohara, Yu Saito, and Toshiyuki
Tanaka. Negative-prompt inversion: Fast image inversion
for editing with text-guided diffusion models. arXiv preprint
arXiv:2305.16807, 2023. 2, 3, 4, 7, 13

[38] Ron Mokady, Amir Hertz, Kfir Aberman, Yael Pritch,
and Daniel Cohen-Or. Null-text inversion for editing real
arXiv preprint
images using guided diffusion models.
arXiv:2211.09794, 2022. 1, 2, 3, 4, 7

[39] Chong Mou, Xintao Wang, Liangbin Xie, Jian Zhang, Zhon-
gang Qi, Ying Shan, and Xiaohu Qie. T2i-adapter: Learning
adapters to dig out more controllable ability for text-to-image
diffusion models. arXiv preprint arXiv:2302.08453, 2023. 2
[40] Alex Nichol, Prafulla Dhariwal, Aditya Ramesh, Pranav
Shyam, Pamela Mishkin, Bob McGrew, Ilya Sutskever, and
Mark Chen. Glide: Towards photorealistic image generation
and editing with text-guided diffusion models. arXiv preprint
arXiv:2112.10741, 2021. 2

[41] Alexander Quinn Nichol and Prafulla Dhariwal. Improved
In International

denoising diffusion probabilistic models.

Conference on Machine Learning, pages 8162–8171. PMLR,
2021. 2

[42] Byong Mok Oh, Max Chen, Julie Dorsey, and Fr´edo Durand.
Image-based modeling and photo editing. In Proceedings of
the 28th annual conference on Computer graphics and inter-
active techniques, pages 433–442, 2001. 2

[43] Hadas Orgad, Bahjat Kawar, and Yonatan Belinkov. Edit-
ing implicit assumptions in text-to-image diffusion models.
arXiv preprint arXiv:2303.08084, 2023. 2

[44] Or Patashnik, Zongze Wu, Eli Shechtman, Daniel Cohen-Or,
and Dani Lischinski. Styleclip: Text-driven manipulation of
stylegan imagery. arXiv preprint arXiv:2103.17249, 2021. 2
[45] Chenyang Qi, Xiaodong Cun, Yong Zhang, Chenyang Lei,
Xintao Wang, Ying Shan, and Qifeng Chen. Fatezero: Fus-
ing attentions for zero-shot text-based video editing. arXiv
preprint arXiv:2303.09535, 2023. 6

[46] Aditya Ramesh, Prafulla Dhariwal, Alex Nichol, Casey Chu,
and Mark Chen. Hierarchical text-conditional image gen-
eration with clip latents. arXiv preprint arXiv:2204.06125,
2022. 2

[47] Aditya Ramesh, Mikhail Pavlov, Gabriel Goh, Scott
Gray, Chelsea Voss, Alec Radford, Mark Chen, and Ilya
arXiv
Zero-shot
Sutskever.
preprint arXiv:2102.12092, 2021. 2

text-to-image generation.

[48] Mengwei Ren, Mauricio Delbracio, Hossein Talebi, Guido
Image deblurring with
arXiv preprint

Gerig, and Peyman Milanfar.
domain generalizable diffusion models.
arXiv:2212.01789, 2022. 2

[49] Robin Rombach, Andreas Blattmann, Dominik Lorenz,
Patrick Esser, and Bj¨orn Ommer. High-resolution image
In Proceedings of
synthesis with latent diffusion models.
the IEEE/CVF Conference on Computer Vision and Pattern
Recognition (CVPR), pages 10684–10695, June 2022. 2
[50] Nataniel Ruiz, Yuanzhen Li, Varun Jampani, Yael Pritch,
Michael Rubinstein, and Kfir Aberman. Dreambooth: Fine
tuning text-to-image diffusion models for subject-driven
generation. arXiv preprint arXiv:2208.12242, 2022. 2
[51] Chitwan Saharia, William Chan, Saurabh Saxena, Lala
Li, Jay Whang, Emily Denton, Seyed Kamyar Seyed
Ghasemipour, Burcu Karagol Ayan, S Sara Mahdavi,
Rapha Gontijo Lopes, et al. Photorealistic text-to-image
diffusion models with deep language understanding. arXiv
preprint arXiv:2205.11487, 2022. 2

[52] Jing Shi, Wei Xiong, Zhe Lin, and Hyun Joon Jung. Instant-
booth: Personalized text-to-image generation without test-
time finetuning. arXiv preprint arXiv:2304.03411, 2023. 2

[53] Jascha Sohl-Dickstein, Eric Weiss, Niru Maheswaranathan,
and Surya Ganguli. Deep unsupervised learning using
In International Confer-
nonequilibrium thermodynamics.
ence on Machine Learning, pages 2256–2265. PMLR, 2015.
2

[54] Kihyuk Sohn, Nataniel Ruiz, Kimin Lee, Daniel Castro
Chin, Irina Blok, Huiwen Chang, Jarred Barber, Lu Jiang,
Glenn Entis, Yuanzhen Li, et al. Styledrop: Text-to-image
generation in any style. arXiv preprint arXiv:2306.00983,
2023. 2

11

Theobalt, and Eric Xing. Multimodal image synthesis and
editing: A survey. arXiv preprint arXiv:2112.13592, 2021.
2

[70] Han Zhang, Jing Yu Koh, Jason Baldridge, Honglak Lee, and
Yinfei Yang. Cross-modal contrastive learning for text-to-
In Proceedings of the IEEE/CVF con-
image generation.
ference on computer vision and pattern recognition, pages
833–842, 2021. 2

[71] Jiaxin Zhang, Kamalika Das, and Sricharan Kumar. On the
robustness of diffusion inversion in image manipulation. In
ICLR 2023 Workshop on Trustworthy and Reliable Large-
Scale Machine Learning Models, 2023. 2

[72] Yuxin Zhang, Weiming Dong, Fan Tang, Nisha Huang,
Haibin Huang, Chongyang Ma, Tong-Yee Lee, Oliver
Deussen, and Changsheng Xu. Prospect: Expanded condi-
tioning for the personalization of attribute-aware image gen-
eration. arXiv preprint arXiv:2305.16225, 2023. 2

[73] Yuechen Zhang, Jinbo Xing, Eric Lo, and Jiaya Jia. Real-
world image variation by aligning diffusion inversion chain.
arXiv preprint arXiv:2305.18729, 2023. 6

[74] Zhongping Zhang, Jian Zheng, Jacob Zhiyuan Fang, and
Bryan A Plummer. Text-to-image editing by image infor-
mation removal. arXiv preprint arXiv:2305.17489, 2023. 2
[75] Minfeng Zhu, Pingbo Pan, Wei Chen, and Yi Yang. Dm-gan:
Dynamic memory generative adversarial networks for text-
to-image synthesis. In Proceedings of the IEEE/CVF Con-
ference on Computer Vision and Pattern Recognition, pages
5802–5810, 2019. 2

[55] Jiaming Song, Chenlin Meng, and Stefano Ermon. Denois-
ing diffusion implicit models. In International Conference
on Learning Representations, 2021. 1, 2, 4, 7

[56] Yang Song, Prafulla Dhariwal, Mark Chen, and Ilya
arXiv preprint
Consistency models.

Sutskever.
arXiv:2303.01469, 2023. 2

[57] Yang Song and Stefano Ermon. Generative modeling by esti-
mating gradients of the data distribution. Advances in Neural
Information Processing Systems, 32, 2019. 2

[58] Yang Song, Jascha Sohl-Dickstein, Diederik P Kingma, Ab-
hishek Kumar, Stefano Ermon, and Ben Poole. Score-based
generative modeling through stochastic differential equa-
tions. arXiv preprint arXiv:2011.13456, 2020. 2

[59] Ming Tao, Hao Tang, Songsong Wu, Nicu Sebe, Xiao-Yuan
Jing, Fei Wu, and Bingkun Bao. Df-gan: Deep fusion gener-
ative adversarial networks for text-to-image synthesis. arXiv
preprint arXiv:2008.05865, 2020. 2

[60] Ryan Tibshirani. Lecture notes on proximal gradient de-
scent. https://www.stat.cmu.edu/˜ryantibs/
convexopt/lectures/prox-grad.pdf, 2019. 5
[61] Narek Tumanyan, Michal Geyer, Shai Bagon, and Tali
Dekel.
Plug-and-play diffusion features for text-driven
image-to-image translation. In Proceedings of the IEEE/CVF
Conference on Computer Vision and Pattern Recognition,
pages 1921–1930, 2023. 6

[62] Andrey Voynov, Qinghao Chu, Daniel Cohen-Or, and Kfir
Aberman. p+: Extended textual conditioning in text-to-
image generation. arXiv preprint arXiv:2303.09522, 2023.
2

[63] Ruichen Wang, Zekang Chen, Chen Chen, Jian Ma, Haonan
Lu, and Xiaodong Lin. Compositional text-to-image synthe-
sis with attention map control of diffusion models. arXiv
preprint arXiv:2305.13921, 2023. 2

[64] Zhendong Wang, Yifan Jiang, Huangjie Zheng, Peihao
Wang, Pengcheng He, Zhangyang Wang, Weizhu Chen,
and Mingyuan Zhou. Patch diffusion: Faster and more
data-efficient training of diffusion models. arXiv preprint
arXiv:2304.12526, 2023. 2

[65] Rundi Wu, Ruoshi Liu, Carl Vondrick, and Changxi Zheng.
Sin3dm: Learning a diffusion model from a single 3d tex-
tured shape. arXiv preprint arXiv:2305.15399, 2023. 2
[66] Tao Xu, Pengchuan Zhang, Qiuyuan Huang, Han Zhang,
Zhe Gan, Xiaolei Huang, and Xiaodong He. Attngan: Fine-
grained text to image generation with attentional generative
adversarial networks. In Proceedings of the IEEE conference
on computer vision and pattern recognition, pages 1316–
1324, 2018. 2

[67] Hui Ye, Xiulong Yang, Martin Takac, Rajshekhar Sunderra-
man, and Shihao Ji. Improving text-to-image synthesis us-
ing contrastive learning. arXiv preprint arXiv:2107.02423,
2021. 2

[68] Jiahui Yu, Yuanzhong Xu, Jing Yu Koh, Thang Luong, Gun-
jan Baid, Zirui Wang, Vijay Vasudevan, Alexander Ku, Yin-
fei Yang, Burcu Karagol Ayan, et al. Scaling autoregres-
sive models for content-rich text-to-image generation. arXiv
preprint arXiv:2206.10789, 2022. 2

[69] Fangneng Zhan, Yingchen Yu, Rongliang Wu, Jiahui Zhang,
Shijian Lu, Lingjie Liu, Adam Kortylewski, Christian

12

A. Proof of Remark 3.1

Remark A.1. Negative-prompt inversion is the exact closed-form solution if we solve null-text inversion optimizations to
track the DDIM reconstruction trajectory {ˆzt}, with ¯zT initialized as ˆzT = z∗
T ,

C = argmin

∅t

||zt−1( ¯zt, ∅t, C) − ˆzt−1||2
2.

(12)

Proof. Following negative-prompt inversion [37], we prove this by induction. Suppose at timestep t, ∅t = C and ¯zt = ˆzt
hold, then we derive ¯zt−1 for timestep t − 1. By definition (Eq. (1) with classifier-free guidance),

¯zt−1 = zt−1(¯zt, t, C, ∅t) =

√
αt−1√
αt

¯zt +

√

αt−1

(cid:32)(cid:115)

1
αt−1

− 1 −

(cid:114) 1
αt

(cid:33)

− 1

˜ϵθ(¯zt, t, C, ∅t).

(13)

Since ¯zt = ˆzt and by Eq. (2),

¯zt = ˆzt =

√

√

αt
αt−1

ˆzt−1 +

√

αt

(cid:32)(cid:114) 1
αt

− 1 −

(cid:115)

1
αt−1

(cid:33)

− 1

ϵθ(ˆzt, t, C).

(14)

Substituting the above into Eq. (13), we have

¯zt−1 = ˆzt−1 +

√

αt−1

(cid:32)(cid:115)

1
αt−1

− 1 −

(cid:114) 1
αt

(cid:33)

− 1

(˜ϵθ(ˆzt, t, C, ∅t) − ϵθ(ˆzt, t, C)) .

(15)

Since ˜ϵθ(ˆzt, t, C, ∅t) − ϵθ(ˆzt, t, C) = (w − 1) (ϵθ(ˆzt, t, C) − ϵθ(ˆzt, t, ∅t)), we have ¯zt−1 = ˆzt−1 if ∅t = C.

B. Reconstruction Guidance

Algorithm 2 Proximal Negative-Prompt Inversion with reconstruction guidance
Input: Given source original sample z0, source condition C, target condition C ′, denoising model ϵθ, proximal function

proxλ(·).

1: ¯zT = DDIMInvert(z0, C, w = 1)
2: ˜zT = ¯zT
3: for t = T to 1 do
4:
5:
6:
7: M = |˜ϵtar − ˜ϵsrc| ≤ λ

˜ϵsrc = ϵθ(˜zt, t, C)
˜ϵtar = ϵθ(˜zt, t, C ′)
˜ϵ = ˜ϵsrc + w · proxλ(˜ϵtar − ˜ϵsrc)

8:

9:

˜z0 = 1√
− 1˜ϵ
αt
if reconstruction guidance and t < Trec then

˜zt −

(cid:113) 1
αt

˜z0 = ˜z0 − ηM ⊙ (˜z0 − z0)

√

√

end if
˜zt−1 =
if inversion guidance and t < Tinv then
˜zt−1 = ˜zt−1 − ηM ⊙ (˜zt−1 − z∗
t−1)

1 − αt−1˜ϵ

αt−1 ˜z0 +

10:
11:
12:
13:
14:
end if
15:
16: end for
17: return ˜z0

We have introduced the concept of “reconstruction guidance” as an additional solution to address the issue of imperfect
DDIM reconstruction. Another straight-forward solution is reconstruction guidance. To do so, we perform one step of
gradient descent on the current predicted original sample ˜z0 to align it with the source sample z0. Similarly, this gradient
descent step is applied to the “unedited” region identified by the mask M = |˜ϵtar − ˜ϵsrc| ≤ λ. The update can be expressed

13

Figure 13. Ablation study of reconstruction guidance. The figure shows visual results obtained by varying the stepsize of performing
reconstruction guidance η from the 0.01 to 1. The first row represents performing guidance when t < 400, while the second shows the
effects of t < 600. The threshold is set to the 70% quantile and hard-thresholding is used.

as ˜z0 ← ˜z0 − ηM ⊙ (˜z0 − z0). The algorithm with reconstruction guidance is outlined in Algorithm 2. In Fig. 13, we
present visual results obtained by varying the stepsize η. The guidance is applied when t < Trec. As observed, when
the guidance strength is small (with a small η), the reconstruction of chopsticks is incomplete. Increasing Trec results in
accurate reconstruction of the chopsticks, however, a large η may introduce artifacts such as an over-amplified contrast ratio.
Based on empirical findings, we generally set Trec = 400 and η = 0.1, although inversion guidance is still preferred over
reconstruction guidance.

14

Input Image𝜂=0.01𝜂=0.1𝜂=0.2𝜂=0.5𝜂=1𝑡<400𝑡<600Prompt: “three white dimsum sushi on brown bowl”“three white dimsum on brown bowl”