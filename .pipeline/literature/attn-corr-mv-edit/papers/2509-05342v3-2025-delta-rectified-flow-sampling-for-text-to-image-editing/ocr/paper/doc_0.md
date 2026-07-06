6
2
0
2

r
p
A
2
1

]

V
C
.
s
c
[

3
v
2
4
3
5
0
.
9
0
5
2
:
v
i
X
r
a

Delta Rectified Flow Sampling for Text-to-Image Editing

Gaspard Beaudouin1,2* Minghan Li1

Jaeyeon Kim3

Sung-Hoon Yoon1,4† Mengyu Wang1,5‡

1Harvard AI and Robotics Lab, Harvard University
2 ´Ecole Nationale des Ponts et Chauss´ees, Institut Polytechnique de Paris
3Computer Science Department, Harvard University
4Multimodal Intelligence and Perception Lab, DGIST
5Kempner Institute for the Study of Natural and Artificial Intelligence, Harvard University

Abstract

We propose Delta Rectified Flow Sampling (DRFS), a novel
inversion-free, path-aware editing framework within rec-
tified flow models for text-to-image editing. DRFS is a
distillation-based method that explicitly models the discrep-
ancy between the source and target velocity fields in or-
der to mitigate over-smoothing artifacts rampant in prior
distillation sampling approaches. We further introduce a
time-dependent shift term to push noisy latents closer to the
target trajectory, enhancing the alignment with the target
distribution. We theoretically demonstrate that disabling
this shift recovers Delta Denoising Score (DDS), bridg-
ing score-based diffusion optimization and velocity-based
rectified-flow optimization. Moreover, under rectified-flow
dynamics, a linear shift schedule recovers the inversion-
free method FlowEdit as a strict special case, yielding a
unifying view of optimization and ODE editing. We con-
duct an analysis to guide the design of our shift term,
and experimental results on the widely used PIE Bench-
mark indicate that DRFS achieves superior editing qual-
ity, fidelity, and controllability while requiring no archi-
tectural modifications. Code is available at https://
github.com/Harvard-AI-and-Robotics-Lab/
DeltaRectifiedFlowSampling.

1. Introduction

Diffusion-based and flow-based generative models [6, 19,
34, 36] have recently achieved remarkable success in high-
fidelity image synthesis and editing, particularly in text-to-
image (T2I) applications [9, 31, 41, 46]. A common ap-

*This work was done during the author’s internship at the Harvard AI

and Robotics Lab, Harvard University.

†Co-corresponding author. shyoon@dgist.ac.kr
‡Co-corresponding author. mengyu wang@meei.harvard.edu

(a) Source
image

(b) RFDS
w/ src prompt

(c) RFDS
w/ tgt prompt

(d) DRFS
w/ tgt prompt

Figure 1. Comparison between RFDS and DRFS (ours). Source
prompt: Brown horse walking in a grassy meadow with an autumn forest
backdrop and target prompt: Zebra walking in a grassy meadow with an
autumn forest backdrop. As shown in (b) and (c), RFDS results in
over-smoothing and detail loss. In contrast, DRFS (d) preserves textures.

proach to text-guided image editing involves optimizing an
input image to align with a new target prompt, while pre-
serving regions that should remain unchanged.

T2I editing has evolved along two primary lines:
non-energy-based methods and energy-based optimiza-
tion methods. Non-energy-based methods, such as RF-
inversion [35], typically perform editing through two con-
ditional velocity fields: one for inversion and one for gen-
eration. These methods often combine heuristic strategies
such as attention injection or latent averaging to improve
fidelity and controllability [5, 41, 46]. For example, FTE-
dit [46] reduces artifacts by averaging outputs across multi-
ple inversion steps, effectively trading off speed for stabil-
ity. FlowEdit [18] eliminates the explicit inversion phase.
Instead, it directly estimates the target latent by calculat-
ing the offset between source and target velocities, enabling
faster inference while maintaining editability.

In contrast, energy-based approaches [9, 31, 48] formu-
late image editing as an explicit optimization problem over
the noise or velocity space. Among them, Score Distillation
Sampling (SDS) [31] and Delta Denoising Score (DDS) [9]
define loss functions based on predicted noise residuals, al-
lowing for efficient optimization guided by frozen diffu-
sion priors. Building on this idea, Rectified Flow Distil-

1

 
 
 
 
 
 
lation Sampling (RFDS) [48] extends energy-based meth-
ods into the velocity field of rectified flow models. By di-
rectly optimizing the sample trajectory using gradients from
pre-trained T2I Rectified Flow priors, RFDS enables ef-
fective plug-and-play editing. However, a key limitation
of RFDS for editing is its over-smoothing artifacts, where
background and high-frequency details are unintentionally
altered, compromising visual fidelity.

In this paper, we introduce Delta Rectified Flow Sam-
pling (DRFS), a novel text-to-image (T2I) editing method
within the rectified flow framework. DRFS addresses the
over-smoothing issue inherent in RFDS by proposing a
novel energy function building on the intuition of DDS,
and also boosts editing performance by introducing a time-
scaled shift term. This shift promotes much better align-
ment with the target distribution, enhances semantic consis-
tency while preserving fine-grained visual details, making
DRFS a path-aware formulation that explicitly leverages the
editing trajectory.

Our empirical evaluations demonstrate that DRFS
outperforms existing state-of-the-art methods, such as
FlowEdit [18], FTEdit [46] and DNAEdit [45]. On the PIE
benchmark, DRFS consistently reduces the editing distance
and improves background preservation metrics compared
to both diffusion-based and rectified-flow baselines, while
achieving the best edited-region CLIP similarity among
SD3- and SD3.5-based methods (Table 1). Moreover, we
demonstrate that this shift term also provides a cohesive
theoretical framework, unifying existing distillation-based
methods and ODE-based FlowEdit under a generalized
viewpoint. Our contributions are threefold:

(i) A rectified-flow specific objective for T2I editing:
residual subtraction. Unlike a naive “delta” that sub-
tracts conditional predictions, DRFS subtracts full residu-
als between model velocity and data dynamics, which can-
cels components shared by source and target dynamics and
yields an RF-specific drift term in the gradient.

(ii) A shifted evaluation state to correct trajectory
mismatch. We explicitly formulate the model-data mis-
match induced by evaluating target velocities off the for-
ward posterior of the ideal edited latent, and introduce a
control variable ct that reduces this mismatch and stabilizes
optimization.

(iii) A unifying view of optimization and ODE sam-
pling. Under rectified-flow parameterization, setting ct = t
recovers the FlowEdit trajectory as a strict special case; we
also connect DRFS to DDS and derive stability-driven de-
sign criteria for ct.

samples from a distribution p1 that is tractable (typically
a standard Gaussian N (0, I)), to a distribution p0 that we
want to model (e.g.
the distribution over images). A tra-
jectory from p1 to p0 is defined by the velocity field via the
ordinary differential equation:

dxt = vθ(xt, t)dt,

t : 1 → 0, x1 ∼ p1.

(1)

To train this velocity field, pairs from the source and target
distributions are interpolated using time-dependent noise
scheduling parameters (at, bt), yielding intermediate states
xt = atx0 + btx1, x0 ∼ p0, x1 ∼ p1. The training ob-
jective, called the conditional flow matching loss, is defined
as

L(θ) = Et,xt

(cid:20)(cid:13)
(cid:13)
(cid:13)vθ(atx0 + btx1, t) − ( ˙atx0 + ˙btx1)
(cid:13)
(cid:13)
(cid:13)

2(cid:21)

.

Rectified Flow (RF) [24] further simplifies this process
by assuming a straight-line trajectory in the latent space,
with at = 1−t, bt = t. Typically, models are trained condi-
tioned on a text prompt φ, resulting in a velocity vector field
vθ(xt, t, φ) that transports toward a conditional target distri-
bution (i.e. images corresponding to the given text prompt
φ).
In practice, sampling from the ordinary differential
equation involves Classifier Free Guidance (CFG) [10] with
a guidance scale w > 1: ˜vθ(xt, t, φ) = w(vθ(xt, t, φ) −
vθ(xt, t, ∅)) + vθ(xt, t, ∅), where ∅ is the null prompt.

Text-to-image (T2I) editing [5, 18] leverages the align-
ment priors of generative models to modify an input im-
0 described by a source prompt φsrc, and produce
age xsrc
an edited image xtgt
0 that semantically aligns with a target
prompt φtgt.

Diffusion Model Distillation Sampling. Score Distil-
lation Sampling (SDS)
[31], Delta Denoising Score
(DDS) [9], and their variants [14, 17, 25, 44] formulate im-
age generation or editing as an optimization problem over
an energy function derived from diffusion models. These
techniques leverage pre-trained T2I diffusion priors to guide
image synthesis that aligns with a given prompt. Let Θ rep-
resent the parameters of a differentiable generator g, where
g(Θ) is the output image to be optimized. The optimization
objective for SDS and DDS can be expressed, respectively:

ESDS

(cid:0)x0 = g(Θ), φ(cid:1) = Et,ε

(cid:104) (cid:13)
(cid:13)εθ(xt, t, φ) − ε)(cid:13)
(cid:13)

2(cid:105)

,

(2)

EDDS

(cid:0)xtgt

0 = g(Θ), xsrc

0 , φtgt, φsrc(cid:1) = Et,ε

(cid:104) (cid:13)

(cid:0)xtgt
(cid:13)εθ
t , t, φsrc(cid:1)(cid:13)
(cid:13)

t , t, φtgt(cid:1)
2(cid:105)

,

(3)

− εθ

(cid:0)xsrc

2. Background and Over-smoothing in RFDS

Flow Matching and Rectified Flow for Generation and
Editing. Flow matching models [2, 23, 24], for text-to-
image generation learn a velocity field vθ that transports

where εθ is the predicted noise from diffusion models.
SDS aligns images with text prompts by minimizing the gap
between predicted and true noise. DDS, tailored for T2I
editing, matches source and target denoising trajectories to
better preserve backgrounds.

2

Rectified Flow Distillation Sampling. RFDS [48] ex-
tends the SDS from diffusion models to flow matching by
defining the following energy function with the velocity
field vθ in Eq. (1):

ERFDS

(cid:0)x0 = g(Θ), φ(cid:1) = Et,ε

(cid:104)(cid:13)
(cid:13)(vθ(xt, t, φ) − ˙xt

2(cid:105)
,

(cid:13)
(cid:13)

(4)
where ˙xt = ˙atx0 + ˙btε, ˙at and ˙bt denote the time deriva-
tives of the noise schedulers at and bt, respectively. With
wRFDS a weighting function (often set to 1), the gradients
w.r.t. generator parameters Θ and the Gaussian noise ε are
respectively approximated as:

∇ΘERFDS(x0 = g(Θ), φ) ≃

(cid:20)

Et,ε

wRFDS(t) (vθ(xt, t, φ) − ˙xt)]

(cid:21)

.

∂x0
∂Θ

Over-smoothing in RFDS. RFDS can be applied to T2I
editing by using φ = φtgt in Eq. (4). However, as shown in
Fig. 1 (b) and (c), it suffers from over-smoothing and loss of
source image details during the editing process. To address
this, [48] additionally proposed iRFDS to invert the image
(by optimizing a noise ε in order to minimize (4)) before
editing, obtaining a favorable noise aligned with the image
structure. However, this requires additional computational
cost. We observe that, similar to SDS, the root cause of
over-smoothing in RFDS lies in the gradient term ∇ΘERFDS
in Eq. (4), which fails to distinguish between regions of the
image that need editing and those that should be preserved.
As a result, non-zero gradients appear even in regions that
are supposed to remain unchanged, leading to the destruc-
tion of high-frequency details in those areas.

3. Delta Rectified Flow Sampling (DRFS)

We introduce Delta Rectified Flow Sampling (DRFS), a
DDS-inspired method designed for text-to-image editing
that explicitly minimizes the distillation sampling discrep-
ancy between source and target prompts, mitigating the
over-smoothing issue observed in RFDS.

Mitigating over-smoothing in RFDS. We begin by re-
visiting a key design principle from DDS (Eq. (3)), which
minimizes the difference between the velocities toward
t ) := vθ(xsrc
the source prompt vθ(xsrc
t , t, φsrc) and target
prompt vθ(xtgt
t ) := vθ(xtgt
t , t, φtgt). Building on this insight,
one can define the energy function as:

E = Et,ε

(cid:104)(cid:13)
(cid:13)vθ(xtgt

t ) − vθ(xsrc

t ) − ( ˙xtgt

t − ˙xsrc

t ))(cid:13)
(cid:13)

2(cid:105)

,

(5)

where xtgt

t = atxtgt

0 + btε and xsrc

0 + btε
and (at, bt) are rectified flow noise schedulers. By intro-
ducing a residual r = v(xt, t, φ) − ˙xt for each respec-
tive φ, one can notice that RFDS energy function becomes

t = atxsrc

Et,ε(∥rtgt∥2).
(5), in contrast, is the difference between
residuals with respect to the target and source prompts, i.e.,
E = Et,ε

∥rtgt − rsrc∥2(cid:105)
(cid:104)

(see Fig. (1) and (S4)).

Consequently, the optimization only penalizes the differ-
ences between the source and target residuals, leaving the
information common to both images essentially untouched.

Sanity Check. Consider the case where φtgt = φsrc. In
that situation, the “common information” corresponds to
the entire image, and optimizing the energy function should
produce no change in the optimized image. At the begin-
ning of optimization, xtgt
0 = xsrc
t , which
leads to E = 0, exactly as expected.

0 , hence xtgt

t = xsrc

DRFS energy function. Using xtgt
t directly in the inter-
polation, however, may cause xtgt
to deviate from the for-
t
ward posterior of the target distribution. Since xtgt
0 lies mid-
way along the editing path from source to target, the in-
terpolated xtgt
t might stray from the intended semantic tra-
jectory. This misalignment weakens the editing effect and
hinders convergence toward the desired target distribution
(see Fig. 2(b)).

To address this, we introduce a simple linear compensa-
t . Specifically, a modified target latent ˆxtgt

t

tion to correct xtgt
is defined as:

t = atxtgt
ˆxtgt

0 + btε + ct(xtgt

0 − xsrc

0 ).

(6)

0 − xsrc

The offset term ct (xtgt
0 ), with ct ≥ 0, incrementally
aligns the sampling trajectory toward the target distri-
bution over time. The correction leads to a more accurate
target velocity vθ(ˆxtgt
t ), mitigating the distortion caused
by the misalignment between source and target paths (see
Fig. 2(c)). To summarize, it reduces model–data mismatch
early in optimization.

The DRFS energy function is defined as follows:

EDRFS

(cid:0)xtgt

0 = g(Θ), xsrc
(cid:104)(cid:13)
(cid:13)vθ(ˆxtgt
Et,ε

0 , φtgt, φsrc(cid:1) =

t ) − vθ(xsrc

t ) − (cid:0) ˙ˆxtgt

t − ˙xsrc
t

2(cid:105)

(cid:1)(cid:13)
(cid:13)

.

(7)

By explicitly differentiating the source and target veloc-
ities, DRFS suppresses gradients in regions that should re-
main unchanged-such as backgrounds-effectively preserv-
ing them. We visualize how these gradients vanish in irrel-
evant areas in the Appendix. Furthermore, the introduction
of the offset term enables a more accurate estimation of the
target velocity. As a result, DRFS reduces over-smoothing
and improves editing performance.

3

(a) RFDS

(b) DRFS with ct = 0:
t = xtgt
ˆxtgt

t

(c) DRFS with ct > 0:
t = xtgt
ˆxtgt
t + ct

(cid:0)xtgt

0 − xsrc

0

(cid:1)

Figure 2. Visual comparison of the sampling strategies for editing. When ct > 0, a shift term ct(xtgt
target trajectory, enhancing precision in the evaluation of vθ(ˆxtgt
green arrows indicate the offset vector from xsrc
0 , scaled by ct. Our new energy function optimization allows to reduce the RFDS oversmoothing,
while introducing the offset (when ct ≥ 0) encourages a straighter and more stable trajectory from source to target distribution, aiding the desired target.

0 − xsrc
t closer to the
t ) to guide the optimization process. The pink cross represents the final edited image. The

0 ) is added to xtgt

t , pushing xtgt

0 to xtgt

Approximated gradient. The gradient of DRFS with re-
spect to the parameters Θ is
(cid:104)(cid:0)vθ(ˆxtgt

∇ΘEDRFS = 2 Et,ε

t ) − ( ˙ˆxtgt

t ) − vθ(xsrc

(cid:1)

(cid:124)

t − ˙xsrc
t )
(cid:125)
(cid:123)(cid:122)
0 −xsrc
0 )

(cid:1)

( ˙at+ ˙ct)(xtgt
∂xtgt
0
∂Θ
(cid:124) (cid:123)(cid:122) (cid:125)
Generator Jacobian

(cid:105)

.

(cid:0) ∂vθ(ˆxtgt
t )
∂ ˆxtgt
t
(cid:123)(cid:122)
Network Jacobian

(cid:124)

(cid:125)

−

∂ ˆxtgt
t
∂xtgt
0
(cid:124) (cid:123)(cid:122) (cid:125)
at+ct

∂ ˙ˆxtgt
t
∂xtgt
0
(cid:124) (cid:123)(cid:122) (cid:125)
˙at+ ˙ct

Following standard practice [29, 31, 48], we approxi-
mate the network Jacobian term with the identity matrix to
avoid the high computational cost of computing it explic-
itly. Additionally, we directly optimize the target latent, i.e.,
Θ = xtgt
0 . These simplifications yield the following DRFS
gradient:

(cid:104)
wDRFS(t) (cid:0)vθ(ˆxtgt
∇ΘEDRFS = Et,ε

t ) − vθ(xsrc
t )

−( ˙at + ˙ct)(cid:0)xtgt

0 − xsrc
0

(cid:1)(cid:1)(cid:105)

,

(8)

where wDRFS(t) = 2(at + ct − ˙at − ˙ct) is a time-dependent
weighting function. To clarify, ∇ΘEDRFS is a function of
xtgt
0 and xsrc
0 . As described in Algorithm 1, the optimization
process of DRFS is initialized with xtgt
0 is
optimized via the approximated gradient in Eq. (8). At each
step of optimization, (t, ε) pair(s) are sampled to calculate
(ˆxtgt

t ) to estimate the expectation.

0 and xtgt

0 = xsrc

t , xsrc

Timestep schedulers and design choice of ct. We com-
pare two strategies for sampling (t, ε) pairs during opti-
mization.

• Descending scheduler begins with large t (high-noise
latents) for coarse update and gradually shifts to small t
(low-noise latents) for refinement.

• Random scheduler [9] samples t uniformly at each step.

We adopt a descending timestep scheduler, which consis-
tently produces better results in practice. In other words, we
begin with large t values and progressively decrease them as
the optimization proceeds.

This choice of time-step scheduling motivates a first con-
dition for the shift coefficient, which is having ct ∝ t, so
that the shift vanishes as t → 0. Indeed, with this formu-
lation, the shift term ct(xtgt
0 − xsrc
0 ) naturally decays as t
decreases, aligning with the fact that xtgt
0 moves closer to
the target distribution in later stages. When t ≃ 0, xtgt
0
should already lie in the target distribution, so no further
shift should be applied. We detail another required initial
condition (ct → 0 as t → 1) in Appendix B.4.

We now investigate the impact of the shift term on the

editing path in the following section.

Algorithm 1 DRFS with descending timestep schedule
Require: Source image xsrc

0 ; prompts (φsrc, φtgt); batch
size B; iterations N ; weight wDRFS(·); optimiser O;
schedule {τj}N
j=1 with 1 = τN > · · · > τ1 > 0; shift
coefficient ct
1: xtgt
0 ← xsrc
0
2: for k = 0 to N − 1 do
t ← τN −k; g ← 0
3:
for i = 1 to B do
4:
εi ∼ N (0, I)
5:
xsrc
t ← (1 − t) xsrc
0 + t εi
t ← (1 − t) xtgt
ˆxtgt
0 + t εi + ct
(cid:104)
wDRFS(t)
vθ(ˆxtgt
g +=
B

▷ Descending schedule
▷ Monte-Carlo sample

t ) − vθ(xsrc

t ) − ( ˙at +

0 − xsrc
0

(cid:0)xtgt

6:
7:

8:

(cid:1)

˙ct)(cid:0)xtgt

0 − xsrc
0

(cid:1)(cid:105)

end for
9:
0 ← O(cid:0)xtgt
xtgt
10:
11: end for
12: return xtgt
0

0 , g(cid:1)

4

4. Theoretical analysis of DRFS

In this section, we show that the DRFS framework pro-
vides a unified theoretical perspective that encompasses
both DDS [9] and the inversion-free editing method
FlowEdit [18]. We further analyze DRFS editing trajecto-
ries and show that the shift coefficient ct jointly controls
path straightness, update magnitude, and error propagation
along the trajectory (see Appendix B.4 for details).

4.1. Connections to DDS and FlowEdit

DDS and DRFS. We prove that EDRFS (Eq. 7) reduces
to EDDS (Eq. 3) when ct = 0. A flow matching model
that predicts a velocity field vθ(x, t, φ) is equivalent to a
diffusion model that predicts a noise with the relation of
x) [52].Therefore,
εθ(x, t, φ) =
the noise difference appearing in EDDS (Eq. 3) can be rewrit-
ten as

(vθ(x, t, φ) − ˙at
at

at
˙btat− ˙atbt

εθ(xtgt

t , t, φtgt) − εθ(xsrc
(cid:16)

at
˙btat − ˙atbt

t , t, φsrc) =

vθ(xtgt

t ) − vθ(xsrc

t ) −

(cid:0)xtgt

t − xsrc
t

(cid:1)(cid:17)

.

˙at
at

Taking expectation on both sides with respect to (t, ε),
the left side corresponds to EDDS Eq. (3), while the right
side becomes equivalent to Eq. (7) in which ct = 0.

FlowEdit and DRFS. FlowEdit [18] is the first inversion-
free editing method that bypasses the costly inversion pro-
cess of generative models. We prove that the editing tra-
jectory of DRFS reduces to FlowEdit [18] under the Rec-
tified Flow parameterization (at, bt) = (1 − t, t) and shift
coefficient ct = t. To avoid notational confusion, we de-
note the editing trajectory as xtgt
0 (t), t : 1 → 0. Hence,
0 and xtgt
xtgt
0 (1) = xsrc
0 (0) correspond to the initial source
image and the final edited result, respectively. FlowEdit
evolves a given source image xtgt
0 over time t : 1 → 0
with the following dynamics.

0 = xsrc

Therefore, FlowEdit is a special case of our DRFS
framework under (at, bt, ct) = (1 − t, t, t), along with a
descending timestep scheduler and a specific learning rate.
Therefore, from this viewpoint, an ordinary differential
equation (9) is interpreted as the flow that minimizes a spe-
cific energy function. Our formulation provides richer opti-
mization possibilities and greater flexibility: the novel time-
dependent shift coefficient we introduce yields a gradual se-
mantic shift that prevents error amplification in early, high-
noise steps and follows a principled, well-defined deriva-
tion.

4.2. Trajectory analysis of DRFS

0,k∥/∥xtgt

0,k}N
k=0 ∥xtgt

In this section, we empirically demonstrate that ct > 0 re-
sults in straighter editing paths and larger updates, taking
the example of ct = ηt. Hence, a large η corresponds to
a large ct. To quantify the straightness of a given editing
path {xtgt
k=0, we define the path–to–chord ratio SR =
(cid:80)N −1
0,N − xtgt
0,k+1 − xtgt
0,0∥. SR = 1 stands
for a perfectly straight path and increases as a path becomes
less straight. As shown in Fig. 3(a), the DRFS editing path
becomes straighter as η increases. In addition, we reveal
that DRFS produces larger update ∥vθ(ˆxtgt
)∥
in Fig. 3(b), meaning that vθ(ˆxtgt
t ) direction differentiates
more from vθ(xsrc
) when ct is larger. This suggests that
t
larger values of ct steer the optimization more aggressively
toward the target prompt, potentially accelerating the edit-
ing process. Taking an intermediate value for ct allows us
to control editing strength and straightness of the editing
path, in order to achieve both good alignment with the tar-
get prompt and a high level of fidelity.

t ) − vθ(xsrc

t

We further detail our choice of the ct coefficient in the
Implementation Details section and in Appendix B.4. We
show empirically in Table 2, and theoretically that both
DDS and FlowEdit (implicit) shift choices are suboptimal.

Straightness SR vs η

Average sum of delta velocity norms vs η

dxtgt

0 (t) =

(cid:104)

(cid:0)xtgt

vθ

0 (t) + xsrc

t − xsrc

0 , t, φtgt(cid:1) − vθ

(cid:0)xsrc

t , t, φsrc(cid:1)(cid:105)
(9)

dt.

3

)
d
t
s
±
n
a
e
m

(

R
S

2

0.00

0.25

0.50

mean ± std

1e+9

8e+8

6e+8

mean ± std

1.00

1.25

1.50

0 (t) + xsrc

At a high level, the design choice in FlowEdit ensures
that the term (xtgt
t − xsrc
0 ) lies within the for-
ward posterior of the target distribution. We now show that
FlowEdit can be viewed as a specific instance of DRFS.
Given the expression of the DRFS energy function (Eq. 7),
0 ) can be interpreted as a ˆxtgt
the term (xtgt
,
at which the velocity with respect to φtgt is evaluated. In-
terpreting this term as the DRFS latent ˆxtgt

0 (t) + xsrc

t − xsrc

yields

t

t

xtgt
0 (t) + xsrc

t − xsrc

0 = (1 − t) xtgt

0 (t) + tε + t(cid:0)xtgt

0 (t) − xsrc
0

= ˆxtgt

t =⇒ DRFS with ct = t.

(a) SR (lower→ straighter)

0.75
η

1.00

1.25

1.50

0.00

0.25

0.50

(b) (cid:80)

t ∥vθ(ˆxtgt

t

) − vθ(xsrc

)∥2

t

0.75
η

Figure 3. Effect of the offset coefficient ct. Subfigure (a) shows that
larger η yields straighter trajectories; (b) shows it also increases update
magnitude via amplified ∥vθ(ˆxtgt

) − vθ(xsrc

)∥2.

t

t

5. Experiments

5.1. Baselines and Implementation Details

Baselines. We compare our method against a range of
representative baselines. Diffusion-based methods include
PnP-Inv [13], P2P [8], and Null-text Inv [27], which rely on
pre-trained diffusion models with different editing strate-

(cid:1)

5

gies. Rectified flow-based methods include RF-Inv [35],
RF-Solver [41], FireFlow [5], FlowEdit [18], and FTE-
dit [46], DNAEdit [45], which perform editing via veloc-
ity field integration or inversion heuristics. Among these,
iRFDS [48] is the only RF distillation-based baseline.

Implementation details. We employ widely adopted
Rectified Flow models, namely the Stable Diffusion series
(SD3 and SD3.5) [6]. An SGD optimizer and a descend-
ing time-step schedule are used. Following our analysis (in
Appendix B.4), we use an intermediate shift coefficient that
increases from 0 to 1 throughout optimization, resulting in
ct = k
T t ≃ (1 − t)t where k and T are the current step
and the number of total steps, respectively. We observed
that this gradual shift helps avoid error amplification in
early, noisy steps, while maintaining background details.
Gradients are computed using a single sampled time step
(batch size = 1), with source and target CFG values re-
spectively set to 6 and 16.5, and with unit weighting as in
previous distillation-based methods. Please refer to the Ap-
pendix for more details.

Evaluation datasets and metrics. We evaluate DRFS on
the PIE benchmark [13], which comprises 700 diverse im-
ages spanning various editing tasks. For assessing recon-
struction quality and background preservation, we report
image-level metrics: LPIPS [51], SSIM [43], MSE, PSNR,
and structure distance [13]. To measure semantic alignment
with the target prompt, we use CLIP similarity [33]. Ad-
ditional results are provided in the Appendix, where we
evaluate on an additional dataset composed of 300 photos
from [1] and a collection of stock images from [30]. Cap-
tions and editing prompts are generated with Qwen VL-7B
[42], and we evaluate DRFS under varying CFG scales to
demonstrate robustness. This additional dataset is also used
in Figure 4.

5.2. Main Results

Main results. DRFS achieves the best overall seman-
tic alignment, attaining the highest CLIP similarity for
the edited prompts (23.83), which indicates closer adher-
ence to the target prompt. It also surpasses RF-Inversion,
FlowEdit, RF-Solver, and FireFlow on all metrics. More-
over, under the SD3 model, DRFS achieves the best
structure-preservation and background-preservation perfor-
mance. Compared with iRFDS, DRFS further yields more
precise edits with higher visual quality while substan-
tially improving background preservation (LPIPS: 93.81 vs.
186.39; MSE: 67.49 vs. 179.76; SSIM: 84.85 vs. 74.59).
These results confirm that DRFS effectively reduces over-
smoothing and irrelevant updates, making it the most bal-
anced SD3-based method. Finally, on SD3.5, DRFS sur-
[18] as well as the recent FTEdit and
passes FlowEdit

DNAEdit [45, 46] on almost all metrics.

Qualitative results. Figure 4 presents editing results
on challenging tasks on our additional dataset, comparing
DRFS with editing baselines. These tasks consist of color
and texture changes, seasonal transformations, object re-
moval, and large-scale landmark replacement. Across these
challenging tasks, DRFS preserves global structure while
applying the requested edits more faithfully than competing
methods. We defer additional qualitative examples to the
Appendix.

5.3. Ablation Studies

Effect of the additional shift term ct. We perform an ab-
lation in which we set ct = 0, ct ≃ (1−t)t (ours), or ct = t,
using the same implementation as before with SD3. Table 2
shows that a non-zero ct improves semantic alignment with
the target prompt (higher CLIP similarity on the edited re-
gion) at the cost of a reduced source fidelity

This behaviour is explained by previous experiments,
where we observed that larger ct values induce larger gra-
dient updates and produce straighter latent trajectories. Ge-
ometrically, as illustrated in Fig. 2, a higher ct pushes the
path further from the source distribution and more directly
toward the target, yielding stronger edits but slightly weaker
background preservation. However, as explained before,
our gradual shift avoids error amplification in early noisy
steps.

Effect of the time-steps scheduler strategy. Across all
our experiments we found that a descending timestep sched-
uler yields more consistent edits than sampling timesteps
uniformly at random (Fig. 6). The intuition is that descend-
ing timesteps realise a coarse-to-fine optimisation: early,
high-noise steps permit large geometric changes (e.g. shape
or pose), whereas the final, low-noise steps refine colours
and texture.
In contrast, a random scheduler interleaves
coarse and fine updates, often introducing visible artefacts.
To isolate the scheduler effect, we set ct = 0 and keep all
other hyper-parameters fixed.

+ rusty

+ crochet

tulip → lion

Figure 6. Qualitative edits produced by our DRFS with different
schedulers. For each triplet: left = source, center = random scheduler,
right = descending scheduler.

6. Related Work

Text-guided Inversion and Editing.
Image editing meth-
ods can broadly be categorized into training-based and
training-free approaches. Training-based methods fine-
tune generative models using triplets—source image, edit-

6

Table 1. Quantitative comparison on the PIE benchmark. The best and second-best results are shown in bold and underlined, respectively.

Method

Model

Structure

Background Preservation

CLIP Similarity

Editing

Distance ×103 ↓ PSNR ↑ LPIPS ×103 ↓ MSE ×104 ↓ SSIM×102 ↑ Whole ↑ Edited ↑

DDIM [37]
Diffusion
DDIM [37]
Diffusion
Null-Text [27] Diffusion
PnP-Inv [13]
Diffusion
PnP-Inv [13]
Diffusion

P2P
PnP
P2P
P2P
PnP

RF-Inv [35]
RF-Solver [41]
FlowChef [29]
FireFlow [5]
FlowEdit [18]
DNAEdit
FlowEdit [18]
iRFDS [48]
FlowEdit [18]
FTEdit [46]
DNAEdit [45]
DRFS (Ours)
DRFS (Ours)

Flux
Flux
Flux
Flux
Flux
Flux
SD3
SD3
SD3.5
SD3.5
SD3.5
SD3
SD3.5

-
RF-Solver
-
RF-Solver
-
-
-
-
-
AdaLN
-
-
-

69.4
28.22
13.44
11.65
24.29

40.6
31.1
34.50
28.3
27.7
18.87
27.24
62.72
12.73
18.17
14.19
23.05
12.00

17.87
22.28
27.03
27.22
22.46

20.82
22.90
22.75
23.28
21.91
24.99
22.13
19.61
26.59
26.62
26.66
23.38
26.97

208.80
113.46
60.67
54.55
106.06

184.8
135.81
211.12
120.82
111.70
95.06
105.46
186.39
56.17
80.55
74.57
93.81
55.83

219.88
83.64
35.86
32.86
80.45

129.1
80.11
71.72
70.39
94.0
50.45
87.34
179.76
33.84
40.24
32.76
67.49
30.76

71.14
79.05
84.11
84.76
79.68

71.92
81.90
72.81
82.82
83.39
85.71
83.48
74.59
89.34
91.50
88.63
84.85
89.41

25.01
25.41
24.75
25.02
25.41

25.20
26.00
23.97
25.98
25.61
25.79
26.83
24.54
26.31
25.74
25.63
26.90
26.45

22.44
22.55
21.86
22.10
22.62

22.11
22.88
21.40
22.94
22.70
22.87
23.67
21.67
23.00
22.27
22.71
23.83
23.17

Source

DRFS

FlowEdit (SD3)

iRFDS

FireFlow

RF-Solver

RF-Inv

Null-Text

green camouflage → red camouflage

+ rainbow and autumn → winter

star → heart

– with stones

Figure 4. Qualitative comparisons on images from our additional dataset and PIE benchmark.

Arc-de-Triomphe → Colosseum

7

+ snow forest

+ watercolor

human → goat

+ jumping

gold → blue

+ bronze

Figure 5. Qualitative edits produced by our DRFS. Each pair indicates the source image (left) and edited result (right).

Table 2. Ablation study on the corrected term ct. The best is shown in bold.

Method

Structure

Background Preservation

CLIP Similarity

Distance ×103 ↓ PSNR ↑ LPIPS ×103 ↓ MSE ×104 ↓ SSIM ×102 ↑ Whole ↑ Edited ↑

DRFS (ct ≃ (1 − t)t)
DRFS (ct = t)
DRFS (ct = 0)

23.05
37.28
8.35

23.38
20.71
28.63

93.81
143.06
44.66

67.49
122.55
21.91

84.85
80.27
90.52

26.90
27.09
25.67

23.83
23.21
22.53

ing instruction, and target image [4, 7, 50]—or source im-
age and prompt pairs to reduce reconstruction errors [15].
Training-free methods often rely on inversion for diffusion
models [13]. DDIM inversion [37] introduced this idea,
later refined by text embedding optimization [27], nega-
tive prompting [26], and other strategies [3, 12, 16, 21, 22,
40]. In addition, [47] introduced an inversion-free editing
scheme.

Inverting Rectified Flow (RF) models is more challeng-
ing due to higher reconstruction errors [20, 35, 42]. Existing
methods address this via dynamic control [35], high-order
solvers [5, 41], noisy latent optimization [29], or fixed-step
refinements [46]. Similar to diffusion editing [8, 32, 39], RF
methods also apply invariance controls such as attention in-
jection [41] or AdaLN feature injection [46]. FlowEdit [18]
is the only inversion-free RF method, enabling efficient
editing without explicit latent recovery. More recently, [45]
refine Gaussian noise by aligning predicted and expected
velocity fields, while [49] decompose the editing prompt
using an LLM and aggregate the resulting flows. Although
promising, the latter relies on an additional LLM and re-
quires more NFEs.

Distillation-based Methods. Score Distillation Sam-
leveraging the priors of diffusion models,
pling [31], i.e.
has been widely studied over the past years [14, 25, 31, 44].
Several extensions [9, 28] refine the SDS objective to im-
prove image editing quality. RFDS [48] introduced a distil-
lation framework based on RF models for text-to-3D syn-
thesis. Its variant, iRFDS, was adapted for image editing by
first inverting the source image through noise optimization,
followed by forward sampling guided by the target prompt.

7. Conclusion

We propose Delta Rectified Flow Sampling (DRFS), a new
distillation-based method for text-to-image editing that is
both inversion-free and training-free. DRFS minimizes the
discrepancy between source and target velocities through an
energy function, mitigating the over-smoothing artifacts of
vanilla RFDS. A time-dependent shift term further guides
noisy latents toward the correct semantic trajectory, reduc-
ing model-data mismatch during optimization. We establish
theoretical connections to DDS and FlowEdit, providing a
unified view of score-based, flow-based optimization and
ODE editing. Overall, DRFS enables efficient editing with-
out architectural changes and offers a principled perspective
on plug-and-play image editing.

8

References

[1] Eirikur Agustsson and Radu Timofte. Ntire 2017 challenge
on single image super-resolution: Dataset and study. In 2017
IEEE Conference on Computer Vision and Pattern Recogni-
tion Workshops (CVPRW), pages 1122–1131, July 2017. doi:
10.1109/CVPRW.2017.150.

[2] Michael S. Albergo, Nicholas M. Boffi, and Eric Vanden-
Eijnden. Stochastic interpolants: A unifying framework for
flows and diffusions, 2023. URL https://arxiv.org/
abs/2303.08797.

[3] Manuel Brack, Felix Friedrich, Katharina Kornmeier,
Linoy Tsaban, Patrick Schramowski, Kristian Kersting, and
Apolin´ario Passos. Ledits++: Limitless image editing us-
ing text-to-image models, 2024. URL https://arxiv.
org/abs/2311.16711.

[4] Tim Brooks, Aleksander Holynski, and Alexei A. Efros. In-
structpix2pix: Learning to follow image editing instructions,
2023. URL https://arxiv.org/abs/2211.09800.
[5] Yingying Deng, Xiangyu He, Changwang Mei, Peisong
inversion of
Wang, and Fan Tang.
Fast
In Forty-
rectified flow for image semantic editing.
second International Conference on Machine Learning,
2025. URL https://openreview.net/forum?id=
JFafMSAjUm.

Fireflow:

[6] Patrick Esser, Sumith Kulal, Andreas Blattmann, Rahim
Entezari, Jonas M¨uller, Harry Saini, Yam Levi, Dominik
Lorenz, Axel Sauer, Frederic Boesel, Dustin Podell, Tim
Dockhorn, Zion English, Kyle Lacey, Alex Goodwin, Yannik
Marek, and Robin Rombach. Scaling rectified flow trans-
formers for high-resolution image synthesis, 2024. URL
https://arxiv.org/abs/2403.03206.

[7] Zigang Geng, Binxin Yang, Tiankai Hang, Chen Li, Shuyang
Gu, Ting Zhang, Jianmin Bao, Zheng Zhang, Han Hu, Dong
Chen, and Baining Guo.
Instructdiffusion: A generalist
modeling interface for vision tasks. CoRR, abs/2309.03895,
2023. doi: 10.48550/arXiv.2309.03895. URL https:
//doi.org/10.48550/arXiv.2309.03895.

[8] Amir Hertz, Ron Mokady, Jay Tenenbaum, Kfir Aberman,
Yael Pritch, and Daniel Cohen-Or. Prompt-to-prompt image
editing with cross attention control, 2022. URL https:
//arxiv.org/abs/2208.01626.

[9] Amir Hertz, Kfir Aberman, and Daniel Cohen-Or. Delta de-
noising score. In Proceedings of the IEEE/CVF International
Conference on Computer Vision (ICCV), pages 2328–2337,
October 2023.

[10] Jonathan Ho and Tim Salimans. Classifier-free diffusion
guidance. In NeurIPS 2021 Workshop on Deep Generative
Models and Downstream Applications, 2021. URL https:
//openreview.net/forum?id=qw8AKxfYbI.
[11] Yufei Huang, Bangyan Liao, Yuqi Hu, Haitao Lin, Lirong
Wu, Siyuan Li, Cheng Tan, Zicheng Liu, Yunfan Liu, Zelin
Zang, Chang Yu, and Zhen Lei. Dacapo: Score distillation
as stacked bridge for fast and high-quality 3d editing. In Pro-
ceedings of the IEEE/CVF Conference on Computer Vision
and Pattern Recognition (CVPR), pages 16304–16313, June
2025.

[12] Inbar Huberman-Spiegelglas, Vladimir Kulikov, and Tomer
Michaeli. An edit friendly ddpm noise space: Inversion and
manipulations, 2024. URL https://arxiv.org/abs/
2304.06140.

[13] Xuan Ju, Ailing Zeng, Yuxuan Bian, Shaoteng Liu, and
Qiang Xu. Direct inversion: Boosting diffusion-based edit-
ing with 3 lines of code, 2023. URL https://arxiv.
org/abs/2310.01506.

[14] Oren Katzir, Or Patashnik, Daniel Cohen-Or, and Dani
In The Twelfth
Lischinski. Noise-free score distillation.
International Conference on Learning Representations,
2024. URL https://openreview.net/forum?id=
dlIMcmlAdk.

[15] Bahjat Kawar, Shiran Zada, Oran Lang, Omer Tov, Huiwen
Chang, Tali Dekel, Inbar Mosseri, and Michal Irani. Imagic:
Text-based real image editing with diffusion models, 2023.
URL https://arxiv.org/abs/2210.09276.
[16] Gwanhyeong Koo, Sunjae Yoon, {Ji Woo} Hong, and
{Chang D.} Yoo. Flexiedit: Frequency-aware latent refine-
In Aleˇs Leonardis,
ment for enhanced non-rigid editing.
Elisa Ricci, Stefan Roth, Olga Russakovsky, Torsten Sat-
tler, and G¨ul Varol, editors, Computer Vision – ECCV 2024
- 18th European Conference, Proceedings, Lecture Notes
in Computer Science (including subseries Lecture Notes in
Artificial Intelligence and Lecture Notes in Bioinformat-
ics), pages 363–379. Springer Science and Business Media
Deutschland GmbH, 2025.
ISBN 9783031730351. doi:
10.1007/978-3-031-73036-8\ 21. Publisher Copyright: ©
The Author(s), under exclusive license to Springer Nature
Switzerland AG 2025.; 18th European Conference on Com-
puter Vision, ECCV 2024 ; Conference date: 29-09-2024
Through 04-10-2024.

[17] Juil Koo, Chanho Park, and Minhyuk Sung. Posterior distil-

lation sampling. In CVPR, 2024.
[18] Vladimir Kulikov, Matan Kleiner,

Inbar Huberman-
Spiegelglas, and Tomer Michaeli. Flowedit: Inversion-free
text-based editing using pre-trained flow models, 2024. URL
https://arxiv.org/abs/2412.08629.

[19] Black Forest Labs. Flux. https://github.com/

black-forest-labs/flux, 2024.

[20] Minghan Li, Chenxi Xie, Yichen Wu, Lei Zhang, and
Mengyu Wang. Five: A fine-grained video editing bench-
mark for evaluating emerging diffusion and rectified flow
models. arXiv preprint arXiv:2503.13684, 2025.

[21] Senmao Li, Joost van de Weijer, Taihang Hu, Fahad Shahbaz
Khan, Qibin Hou, Yaxing Wang, and Jian Yang. Styledif-
fusion: Prompt-embedding inversion for text-based editing.
arXiv preprint arXiv:2303.15649, 2023.

[22] Haonan Lin, Mengmeng Wang, Jiahao Wang, Wenbin An,
Yan Chen, Yong Liu, Feng Tian, Guang Dai, Jingdong Wang,
and Qianying Wang. Schedule your edit: A simple yet effec-
tive diffusion noise schedule for image editing, 2024. URL
https://arxiv.org/abs/2410.18756.

[23] Yaron Lipman, Ricky T. Q. Chen, Heli Ben-Hamu, Maxi-
milian Nickel, and Matthew Le. Flow matching for gen-
In The Eleventh International Confer-
erative modeling.
ence on Learning Representations, 2023. URL https:
//openreview.net/forum?id=PqvMRDCJT9t.

9

[24] Xingchao Liu, Chengyue Gong, and Qiang Liu.

Flow
straight and fast: Learning to generate and transfer data
In ICLR, 2023. URL https://
with rectified flow.
openreview.net/forum?id=XVjTT1nw5z.

[25] David McAllister, Songwei Ge, Jia-Bin Huang, David W.
Jacobs, Alexei A Efros, Aleksander Holynski, and Angjoo
Kanazawa. Rethinking score distillation as a bridge be-
In The Thirty-eighth Annual
tween image distributions.
Conference on Neural Information Processing Systems,
2024. URL https://openreview.net/forum?id=
I8PkICj9kM.

[26] Daiki Miyake, Akihiro Iohara, Yu Saito, and Toshiyuki
Tanaka. Negative-prompt inversion: Fast image inversion
for editing with text-guided diffusion models, 2024. URL
https://arxiv.org/abs/2305.16807.

[27] Ron Mokady, Amir Hertz, Kfir Aberman, Yael Pritch, and
Daniel Cohen-Or. Null-text inversion for editing real im-
ages using guided diffusion models, 2022. URL https:
//arxiv.org/abs/2211.09794.

[28] Hyelin Nam, Gihyun Kwon, Geon Yeong Park, and
Jong Chul Ye. Contrastive denoising score for text-guided
the
latent diffusion image editing.
IEEE/CVF Conference on Computer Vision and Pattern
Recognition (CVPR), pages 9192–9201, June 2024.

In Proceedings of

[29] Maitreya Patel, Song Wen, Dimitris N. Metaxas, and Yezhou
Yang. Steering rectified flow models in the vector field
for controlled image generation, 2024. URL https://
arxiv.org/abs/2412.00100.

[30] Pixabay. Pixabay. https://pixabay.com/. License:

CC0; accessed 15 May 2025.

[31] Ben Poole, Ajay Jain, Jonathan T. Barron, and Ben Milden-
hall. Dreamfusion: Text-to-3d using 2d diffusion.
In
The Eleventh International Conference on Learning Repre-
sentations, 2023. URL https://openreview.net/
forum?id=FjNys5c7VyY.

[32] Chenyang Qi, Xiaodong Cun, Yong Zhang, Chenyang Lei,
Xintao Wang, Ying Shan, and Qifeng Chen. Fatezero: Fus-
ing attentions for zero-shot text-based video editing, 2023.
URL https://arxiv.org/abs/2303.09535.
[33] Alec Radford, Jong Wook Kim, Chris Hallacy, Aditya
Ramesh, Gabriel Goh, Sandhini Agarwal, Girish Sastry,
Amanda Askell, Pamela Mishkin, Jack Clark, Gretchen
Krueger, and Ilya Sutskever. Learning transferable visual
models from natural language supervision. In Marina Meila
and Tong Zhang, editors, Proceedings of the 38th Interna-
tional Conference on Machine Learning, volume 139 of Pro-
ceedings of Machine Learning Research, pages 8748–8763.
PMLR, 18–24 Jul 2021. URL https://proceedings.
mlr.press/v139/radford21a.html.

[34] Robin Rombach, Andreas Blattmann, Dominik Lorenz,
Patrick Esser, and Bj¨orn Ommer. High-resolution image syn-
thesis with latent diffusion models, June 2022.

[35] Litu Rout, Yujia Chen, Nataniel Ruiz, Constantine Carama-
nis, Sanjay Shakkottai, and Wen-Sheng Chu. Semantic im-
age inversion and editing using rectified stochastic differ-
In The Thirteenth International Confer-
ential equations.
ence on Learning Representations, 2025. URL https:
//openreview.net/forum?id=Hu0FSOSEyS.

[36] Axel Sauer, Frederic Boesel, Tim Dockhorn, Andreas
Blattmann, Patrick Esser, and Robin Rombach. Fast high-
resolution image synthesis with latent adversarial diffusion
In SIGGRAPH Asia 2024 Conference Papers,
distillation.
pages 1–11, 2024.

[37] Jiaming Song, Chenlin Meng, and Stefano Ermon. De-
noising diffusion implicit models. In International Confer-
ence on Learning Representations, 2021. URL https:
//openreview.net/forum?id=St1giarCHLP.
[38] Xuan Su, Jiaming Song, Chenlin Meng, and Stefano Ermon.
Dual diffusion implicit bridges for image-to-image transla-
tion. In The Eleventh International Conference on Learning
Representations, 2023. URL https://openreview.
net/forum?id=5HLoTvVGDe.

[39] Narek Tumanyan, Michal Geyer, Shai Bagon, and Tali
Plug-and-play diffusion features for text-driven
URL https : / /

Dekel.
image-to-image translation, 2022.
arxiv.org/abs/2211.12572.

[40] Bram Wallace, Akash Gokul, and Nikhil Naik. Edict: Exact
diffusion inversion via coupled transformations, 2022. URL
https://arxiv.org/abs/2211.12446.

[41] Jiangshan Wang, Junfu Pu, Zhongang Qi, Jiayi Guo, Yue
Ma, Nisha Huang, Yuxin Chen, Xiu Li, and Ying Shan.
In Forty-
Taming rectified flow for inversion and editing.
second International Conference on Machine Learning,
2025. URL https://openreview.net/forum?id=
uDreZphNky.

[42] Peng Wang, Shuai Bai, Sinan Tan, Shijie Wang, Zhihao Fan,
Jinze Bai, Keqin Chen, Xuejing Liu, Jialin Wang, Wenbin
Ge, Yang Fan, Kai Dang, Mengfei Du, Xuancheng Ren, Rui
Men, Dayiheng Liu, Chang Zhou, Jingren Zhou, and Jun-
yang Lin. Qwen2-vl: Enhancing vision-language model’s
perception of the world at any resolution, 2024. URL
https://arxiv.org/abs/2409.12191.

[43] Z. Wang, A.C. Bovik, H.R. Sheikh, and E.P. Simoncelli.
Image quality assessment: From error visibility to struc-
IEEE Transactions on Image Processing,
tural similarity.
page 600–612, Apr 2004. doi: 10.1109/tip.2003.819861.
URL http://dx.doi.org/10.1109/tip.2003.
819861.

[44] Zhengyi Wang, Cheng Lu, Yikai Wang, Fan Bao, Chongx-
uan Li, Hang Su, and Jun Zhu. Prolificdreamer: High-
fidelity and diverse text-to-3d generation with variational
In Thirty-seventh Conference on Neu-
score distillation.
ral Information Processing Systems, 2023. URL https:
//openreview.net/forum?id=ppJuFSOAnM.
[45] Chenxi Xie, Minghan Li, Shuai Li, Yuhui Wu, Qiaosi Yi,
and Lei Zhang. DNAEdit: Direct noise alignment for
In The Thirty-ninth An-
text-guided rectified flow editing.
nual Conference on Neural Information Processing Systems,
2025. URL https://openreview.net/forum?id=
JxBA9OJExP.

[46] Pengcheng Xu, Boyuan Jiang, Xiaobin Hu, Donghao Luo,
Qingdong He, Jiangning Zhang, Chengjie Wang, Yunsheng
Wu, Charles Ling, and Boyu Wang. Unveil inversion and
invariance in flow transformer for versatile image editing,
2025. URL https://arxiv.org/abs/2411.15843.

10

[47] Sihan Xu, Yidong Huang, Jiayi Pan, Ziqiao Ma, and Joyce
Chai.
Inversion-free image editing with natural language,
2023. URL https://arxiv.org/abs/2312.04965.
[48] Xiaofeng Yang, Chen Cheng, Xulei Yang, Fayao Liu, and
Guosheng Lin. Text-to-image rectified flow as plug-and-
In The Thirteenth International Conference
play priors.
on Learning Representations, 2025. URL https : / /
openreview.net/forum?id=SzPZK856iI.

[49] Sung-Hoon Yoon, Minghan Li, Gaspard Beaudouin, Con-
gcong Wen, Muhammad Rafay Azhar, and Mengyu Wang.
Flow decomposition for inversion-free text-
Splitflow:
In The Thirty-ninth Annual Confer-
to-image editing.
ence on Neural Information Processing Systems, 2025.
URL https : / / openreview . net / forum ? id =
lRs6qSMKH1.

[50] Kai Zhang, Lingbo Mo, Wenhu Chen, Huan Sun, and Yu Su.
Magicbrush: A manually annotated dataset for instruction-
guided image editing. In Thirty-seventh Conference on Neu-
ral Information Processing Systems Datasets and Bench-
marks Track, 2023. URL https://openreview.net/
forum?id=ZsDB2GzsqG.

[51] Richard Zhang, Phillip Isola, Alexei A. Efros, Eli Shecht-
man, and Oliver Wang. The unreasonable effectiveness of
In 2018 IEEE/CVF
deep features as a perceptual metric.
Conference on Computer Vision and Pattern Recognition,
Jun 2018. doi: 10.1109/cvpr.2018.00068. URL http:
//dx.doi.org/10.1109/cvpr.2018.00068.
[52] Qinqing Zheng, Matt Le, Neta Shaul, Yaron Lipman, Aditya
Grover, and Ricky T. Q. Chen. Guided flows for genera-
tive modeling and decision making, 2023. URL https:
//arxiv.org/abs/2311.13443.

11

Delta Rectified Flow Sampling for Text-to-Image Editing
Appendix

A. Diffusion Models

A.1. Diffusion models background

Diffusion models define a forward process that gradually
adds Gaussian noise to a clean image (or its latent) x0 and
a reverse (denoising) process that recovers x0 from a noisy
sample.

Given noise schedulers at and bt, the forward process is

defined as:

xt = atx0 + btε,

x0 ∼ p0, ε ∼ N (0, I).

(S1)

In practice, schedulers are chosen as

√

¯αt,

at =

√

bt =

1 − ¯αt,

where ¯α0 = 1, ¯αT = 0. A neural network εθ is then trained
to predict the noise ε from a noisy input using the loss func-
tion:

LDDPM(θ) = Et∼U {1,...,T }, x0∼p0, ε∼N (0,I)

(cid:104)

∥εθ(atx0 + btε, t) − ε∥2(cid:105)

.

(S2)

Once we have a pretrained neural network ϵθ, clean images
can be sampled in various ways. For simplicity, below, we explain
a deterministic sampling process (DDIM [37]). From an initial
gaussian noise xT ∼ N (0, I), {xt}T
t=0 are recursively defined as:

xt−1 = at−1

(cid:18) xt − bt εθ(xt, t)
at

(cid:19)

+ bt−1 εθ(xt, t).

(S3)

Score function. Note that the forward process Eq.
(S1) in-
duces a marginal distribution of xt, which we denote as pt. The
score function of pt is defined as the gradient of the log-density:
s(xt, t) : = ∇xt log pt(xt). The ground truth score function and
the truth noise prediction exhibit the following connection:

s(xt, t) = ∇xt log pt(xt) = −

E[ϵ | xt]
bt

.

Therefore, a diffusion model that predicts noise can be interpreted
as a model that predicts the score function with the relation of
sθ(xt, t) = − εθ (xt,t)

.

bt

A.2. Reconstruction errors

We compare the reconstruction accuracy of (i) a diffusion model
inverted with DDIM and (ii) a rectified-flow model inverted with
a first-order (Euler) solver. For each method we run an inversion
then reconstruction and measure the full reconstruction error at
every time-step t.

12

Algorithm S1 DDIM inversion — reconstruction error
Require: Source image x0; total steps T

1: for t = 0 to T − 1 do

2:

xt+1 ← at+1

(cid:18) xt − btεθ(xt, t)
at

▷ DDIM inversion
(cid:19)

+ bt+1 εθ(xt, t)

3: end for
4: ˜xT ← xT
5: for t = T − 1 down to 0 do

6:

˜xt ← at

bt εθ(˜xt+1, t + 1)

▷ DDIM reconstruction

(cid:18) ˜xt+1 − bt+1εθ(˜xt+1, t + 1)
at+1

(cid:19)

+

7: end for
8: et ← ∥˜xt − xt∥2 for all t ∈ {0, . . . , T − 1}
9: return e = (e0, . . . , eT −1)

The per-step approximation used is εθ(xt, t) ≈ εθ(xt+1, t).

Algorithm S2 Rectified-flow inversion — reconstruction
error
Require: Source image x0; total steps T

▷ Euler inversion

xti+1 ← xti − (ti − ti+1) vθ(xti , ti)

1: for i = 0 to T − 1 do
2:
3: end for
4: ˜xtT ← xtT
5: for i = T − 1 down to 0 do
6:
7: end for
8: eti ← ∥˜xti − xti∥2 for all i ∈ {0, . . . , T − 1}
9: return e = (et0 , . . . , etT −1)

˜xti ← ˜xti+1 + (ti − ti+1) vθ(˜xti+1, ti+1)

▷ Euler reconstruction

Here the per-step approximation is vθ(xti , ti) ≈ vθ(xti+1 , ti).

Figure S1 plots the resulting error curves for a diffusion model
(SD1.5) and a rectified-flow model (SD3).

Reconstruction error

SD3
SD1.5

r
o
r
r
e

n
o
i
t
c
u
r
t
s
n
o
c
e
R

6.00e+02

4.00e+02

2.00e+02

0.00e+00

0

10

20
30
Step index i

40

50

Figure S1. Reconstruction-error comparison between diffusion and
rectified-flow models.

The gap can stem from two key architectural differences: dif-
fusion models employ the scheduler (at, bt) = (
1 − ¯αt),
whereas rectified-flow models use the linear scheduler (1 − t, t);
and diffusion models directly predict the noise ε, while rectified-
flow models predict the velocity u = ε − x0.

¯αt,

√

√

The rectified-flow reconstruction error is significantly
higher across all steps, motivating our investigation of
inversion-free editing methods.

A.3. Distillation Sampling paradigm

Figure (S2) represents the position of our DRFS in the Distillation
Sampling paradigm.

Table S1. Efficiency on PIE (700 edits) on SD3. Mean ± std over
images.

Method

NFE ↓ Peak VRAM (GB) ↓ Time (s/edit) ↓

FlowEdit (official ODE)
iRFDS
DRFS (ours)

33
2800
50

18.52 ± 0.01
37.86 ± 0.01
18.53 ± 0.03

4.9 ± 0.4
145.3 ± 2.7
7.3 ± 1.3

B.4. On the shift schedule

Under a descending timestep schedule, early iterations operate at
high noise (t ≃ 1), where gradients are noisier and the current
estimate xk
0 is least accurate. A large early shift can reinject these
errors into future velocity queries and cause drift.

Figure S2. DRFS in the Distillation Sampling paradigm

B. Additional implementation details

An implementation of our method is available in the code ap-
pendix.

B.1. Stable Diffusion 3

We used a batch size of 1 and a unit weighting function, follow-
ing [9]. We set the source and target CFG values to 6 and 16.5,
respectively, and performed 50 optimization steps using the Stable
Diffusion descending time-steps scheduler.

We used this setting for all figures plotted in the paper unless

stated otherwise.

During the very noisy early time-steps we apply a small learn-
ing rate to avoid drifting too far from the source image while still
permitting non-rigid edits. The rate is increased in the second half
of optimization, where latents are cleaner and substantive edits are
easier to apply, and then gently decayed at the final few steps,
when further changes are unlikely to be beneficial.

e
t
a
R
g
n
i
n
r
a
e
L

0.04

0.03

0.02

0.01

0.00

0

10

20

30

40

50

Step

Figure S3. Learning rate used in our optimization.

B.2. Stable Diffusion 3.5

We used the same hyperparameters as SD3, except for CFG, where
we set the source and target CFG values to 5.5 and 13.5 , respec-
tively.

B.3. Efficiency and computational cost

All experiments were conducted on a single NVIDIA RTX A6000
GPU (48 GB VRAM), with 16 CPU cores and 64 GB of RAM.
On average, on SD3, one edit takes 7.3 seconds using our DRFS
method, compared to 4.9 seconds with FlowEdit and 2 minutes and
26 seconds with the distillation-based method iRFDS (averaged
over 700 edits from the PIE benchmark).

Let ˆxt(x0) denote the shifted forward state used to query target
0 be an ideal edited latent, and define the current
0. With rectified-flow forward

velocities, let x⋆
optimization error ek := xk
(1 − t)x0 + tε, introducing the shift yields

0 − x⋆

ˆxt(x0) = (1 − t)x0 + tε + ct(x0 − xsrc

0

).

Define At := (1−t)+ct. Then the shift amplifies the optimization
error as

ˆxt(xk
so At directly controls error reinjection.

0 ) − ˆxt(x⋆

0) = At ek,

Moreover, if we assume that vθ(·, t, φ) is Lt-Lipschitz in x,

the velocity mismatch is bounded by

∥vθ(ˆxt(xk

0 ), t, φtgt) − vθ(x⋆

t , t, φtgt)∥ ≤ Lt

(cid:0)At∥ek∥ + ct∥∆∥(cid:1),

where ∆ := x⋆

0 − xsrc

0

and x⋆

t := (1 − t)x⋆

0 + tε.

Since ∥ek∥ is largest early, we require At to be small near t ≃
1 while keeping a non-zero shift at mid-noise to improve target
alignment.

This motivates ct → 0 as t → 0 and t → 1, and our simple
choice ct = t(1 − t). In contrast, FlowEdit uses ct = t, which
gives At ≡ 1 (no attenuation), while ct = t(1 − t) yields At =
1 − t2 → 0 as t → 1.

B.5. Additional details

For Fig. 1, we took the official implementation of RFDS [48],
adapted to start the optimization from the source image, and
slightly reduced the target CFG.

For Fig. 3a and 3b, we used 20 images, source and target

prompts from PIE benchmark.

For Fig. 6, we used ct = 0, 40 optimisation steps and simply
a constant learning rate of 0.02, and same CFG values as before,
to highlight and isolate the impact of the scheduler strategy. To
try a good optimization set-up, we tested some target CFG values
between between 12.5 and 18.5.

The results from the table 1 of PIE benchmark of diffusion
based methods were taken from [13]. The results from FireFlow,
RFSolver and RF-Inv, were taken from the FireFlow paper, and
completed on the the LPIPS and MSE metrics by running the eval-
uation ourselves with each official implementation. For FlowEdit
and iRFDS, we also used the official implementations, to run the
benchmark.

When computing the metrics on our additional dataset (Fig.

S5), we also took the official implementation of each model.

13

B.6. Additional dataset generation details

We used the Qwen2.5-VL-7B-Instruct [42] model to generate
more than 300 source captions and target prompts.
• Prompt used to caption source images:

Describe simply this image in just very
few words

• Prompt used to generate target prompts:

Given the original description
{source_prompt}
Generate a new description by modifying
the most important object, attribute:
the description should have a completely
different meaning, by just and only
changing a (or 2 MAXIMUM) word(s). You
can also add or remove a new object,
attribute, etc. in the description.
The change should totally alter the
meaning or visual content of the
description.
All other words MUST remain the same and
in the same order. Return only the new
description.

C. Additional results

C.1. Effective gradient cancellation in irrelevant

parts

Rewritting Eq. 8, we have

∇ΘEDRFS = Et,ε

(cid:2)wDRFS(t)(cid:0)vθ(ˆxtgt
(cid:2)wDRFS(t)(cid:0) ˙ˆxtgt
(cid:2)wDRFS(t)(cid:0)vθ(ˆxtgt

t ) − vθ(xsrc
t − ˙xsrc
t ) − ˙ˆxtgt

(cid:1)(cid:3)

(cid:1)(cid:3)

t

= −Et,ε
= Et,ε

t )(cid:1)(cid:3)

− Et,ε

(cid:2)wDRFS(t)(cid:0)vθ(xsrc

t
t ) − ˙xsrc
t

(cid:1)(cid:3).

(S4)

We use the notation ∇ERFDS(xsrc

t , φsrc)
for respectively the first and the second term in Equation S4, when
using only one (t, ε) pair to compute the gradients.

, φsrc) and ∇ERFDS(xsrc

t

Figure S4 visualize the DRFS gradients, and its differential na-
ture, cancelling irrelevant gradients in irrelevant areas. This prop-
ery clearly echoes DDS [9]. However, the introduction of the ct
term in ˆxtgt
t , gives straighter paths and larger gradient updates, so
a much more effective editing. DDS official implementation uses
200 optimization, while we use 50 optimization steps with DRFS.

C.2. Result on our additional dataset for different

CFG values

On the additional dataset described in B.6, we measured LPIPS
and CLIP similarity for several methods across a range of target
CFG scales (directly written on Fig. S5). As the plot shows,
DRFS consistently outperforms all baselines, striking the best bal-
ance between background preservation and adherence to the target
prompt.

C.3. More qualitative results

We provide additional qualitative results. First, we show editing
outputs produced by our DRFS in Fig. S6. Then, in Fig. S7, we

14

present a detailed comparison on images from the PIE benchmark
between FlowEdit [18], iRFDS [48], FireFlow [5], RF-Solver [41],
RF Inversion [35], and Direct Inversion + P2P [13]. Results are
produced using SD3.

C.4. Structural edits

We also report challenging category-level PIE results. DRFS con-
sistently improves both alignment and fidelity.

Table S2. Category-level PIE results on challenging edits (SD3).
Lower LPIPS indicates better structural preservation, higher CLIP
indicates stronger semantic alignment.

Method

FlowEdit
DRFS (ours)

Change Object Pose

Change Image Style

LPIPS ×103 ↓ CLIP ↑ LPIPS ×103 ↓ CLIP ↑

102.6
91.4

22.87
23.26

116.2
107.4

27.38
27.58

C.5. Comparison with Instruction-based methods.

We compare DRFS to prominent instruction-driven editors on PIE.
DRFS achieves best overall performance without training on large
paired datasets.

Method

Struct. dist. ×103 ↓ LPIPS ×103 ↓ SSIM ×102 ↑ CLIPedit ↑

InstructPix2Pix [4]
MagicBrush [50]
DRFS (ours)

58.80
45.53
23.05

159.38
86.59
93.81

76.75
83.09
84.85

21.75
22.18
23.83

C.6. More ablation studies

Batch size. We evaluated the effect of different batch sizes B
when estimating the gradient in (8). Increasing B improves both
structural integrity and background preservation, while maintain-
In particular, the B = 5 set-
ing comparable editing strength.
ting further widens the gap against all baselines. However, since
the computational cost scales linearly with B, we opt for B = 1
throughout the paper, which already outperforms the baselines.

Optimizer. We compare vanilla SGD and Adam optimizers on
the PIE benchmark (Table S4). Following Hertz et al. [9], we find
that vanilla SGD produces higher-quality edits. Using only 50 op-
timization steps is sufficient to obtain strong results (thanks to the
straighter path and larger updates afforded by our added shift term)
whereas DDS [9] requires 200 steps. For a fair comparison, we
also evaluate (i) SGD with a constant learning rate of 0.02 and (ii)
Adam with the same rate, in both cases omitting the first few noisy
steps. All other hyperparameters are identical.

We found that the following explanation made in [9] was also
true in rectified flow models. The difference in quality arises from
Adam’s adaptive normalization of gradients. For simplicity, con-
, where
sider the Adagrad update: Θk ← Θk−1 − α

gk√
(cid:80)k

i=1 g2
i

gk is the gradient at step k and α is the learning rate. Normal-
izing by the accumulated squared gradients can magnify outliers
and downweight consistently informative gradients. This results in
a an extremely low adherence to the target prompt in the ADAM
case.

”Brown horse” → ”Zebra”

∇EDRFS

∇ERFDS(ˆxtgt

t , φtgt)

∇ERFDS(xsrc

t

, φsrc)

Figure S4. DRFS gradients. DRFS gradients cancel out in irrelevant parts of the image.

Table S3. Impact of batch size on PIE benchmark. The best is shown in bold.

Method

Model

Structure

Background Preservation

CLIP Similarity

Editing Distance ×103 ↓ PSNR ↑ LPIPS ×103 ↓ MSE ×104 ↓ SSIM×102 ↑ Whole ↑ Edited ↑

DRFS (B=1)
DRFS (B=5)

SD3
SD3

-
–

23.05
21.50

23.38
23.92

93.81
87.68

67.49
60.22

84.85
85.68

26.90
26.92

23.83
23.70

With these notations we can now write the edited image xtgt
0 :

xtgt
0 = xsrc

1 +

= xsrc

0 +

= xsrc

0 +

(cid:90) 0

1
(cid:90) 1

0
(cid:90) 0

1

vθ(xtgt

t , φtgt, t)dt

vθ(xsrc

t , φsrc, t)dt +

(cid:90) 0

1

vθ(xtgt

t , φtgt, t)dt

(cid:0)vθ(xtgt

t , φtgt, t) − (vθ(xsrc

t , φsrc, t)(cid:1)dt

Figure S5. Comparison between LPIPS and CLIPScore on 340 source
images and editing prompts. Higher CLIPScore indicates better semantic
alignment with the target prompt, while lower LPIPS indicates better
perceptual similarity to the reference image.

DDIB are two concatenated Schrodinger Bridges: they traverse
through two one forward and one reversed (PF-ODE is special lin-
ear or degenerate Schrodinger Bridge). DDIB has the interesting
Exact Cycle Consistency property.

DDS sampling. A recent work [11] proposed using diffusion
weighting to define a DDS style diffusion sampling, we define
(xtgt
1,DDS = xsrc
0 :

t,DDS)t∈[1,0] by solving an ODE starting from xtgt

D. Connection between DRFS and DDIB

= xsrc

0 +

xtgt
0,DDS = xsrc

0 +

(cid:90) 1

0
(cid:90) 0

1

w(t)(cid:0)εθ(˜xtgt

t , φtgt, t) − εθ(˜xsrc

t , φsrc, t)(cid:1)dt

˜w(t)(cid:0)vθ(˜xtgt

t , φtgt, t) − vθ(˜xsrc

t , φsrc, t)(cid:1)dt

DDIB. Dual Diffusion Implicit Bridge (DDIB)
[38] leverage
two ODEs, and was designed for image translation. Given a source
images xsrc
0 , the source ODE runs in the forward direction to con-
vert the source to the latent noise, and the reverse the ODE with
target prompts then constructs target images xtgt
0 . The source tra-
jectory (xsrc

t )t∈[0,1] and target trajectory (xtgt

t )t∈[0,1]

t = ODESolve(xsrc
xsrc
t = ODESolve(xtgt
xtgt

0 , v(·, φsrc, t), 0, t)
1 , v(·, φsrc, t), 1, t)

15

where

t = atxtgt
˜xtgt

t,DDS + btε

and

t = atxsrc
˜xsrc

0 + btε.

Hence we can clearly see that DDS is an approximation of the
DDIB, with approximated ˜xtgt
t and ˜xsrc
0 + btε
is a relatively valid hypothesis, whereas ˜xtgt
t,DDS + btε ̸=
xtgt
t = atxtgt
1,DDS = xsrc
0 ̸=
0 . ˜xtgt
xtgt
t will always be too close from the source image than the
real xtgt
t

t = atxtgt
t + btε is not, because for example xtgt

t . Taking ˜xsrc

t = atxsrc

from DDIB.

DRFS. To tackle this issue, we improve this approximation by
adding a term ct(xtgt
toward the target
distribution:

t ) to push more ˜xtgt
t

t,DDS −xsrc

t = atxtgt
˜xtgt

t,DDS + btε + ct(xtgt

t,DDS − xsrc
t )

Table S4. Comparison of different optimizers on the PIE benchmark. The best and second best results are bolded and underlined, respectively.

Method

Model

Structure

Background Preservation

CLIP Similarity

Editing Distance ×103 ↓ PSNR ↑ LPIPS ×103 ↓ MSE ×104 ↓ SSIM×102 ↑ Whole ↑ Edited ↑

DRFS (SGD+dynamic lr)
DRFS (SGD+constant lr)
DRFS (ADAM)

SD3
SD3
SD3

-
–
–

23.05
24.55
12.09

23.38
22.45
25.87

93.81
96.21
56.98

67.49
79.80
33.59

84.85
84.72
88.95

26.90
26.54
24.10

23.83
23.21
21.07

DRFS can be interpreted as an enhanced approximation of
DDIB, with a careful designed ct in order to get strong editing
perfomance while keeping good fidelity.

E. Limitations and Future Works

Our current formulation is limited to rectified flow models.

Extending DRFS into more models would be a promising di-
rection. Additionally, DRFS could benefit from integration with
existing inversion techniques, such as attention injection, to further
enhance edit controllability. We also include and discuss DRFS
failure cases.

F. Broader Impact

Our work introduces a new method for editing real images using
state-of-the-art text-to-image rectified flow models. A potential
societal risk of this technology includes the generation and spread
of misinformation, misleading imagery, or manipulated content.
To mitigate such risks, we will release our code with an appropri-
ate licence that discourages harmful uses (offensive, or dehuman-
izing content, or content negatively targeting individuals, com-
munities, cultures, or religions). Furthermore, we highlight that
significant research and technological progress has recently been
made towards detecting and limiting these harmful applications.

G. Failure case study

Fig. S8 shows several failure cases of DRFS. We observe that
these failure cases reflect previously acknowledged common chal-
lenges in T2I editing, where a pretrained model struggles to predict
an accurate velocity for out-of-distribution images.

Furthermore,

in scenarios that require substantial changes,
DRFS exhibits limited editing strength due to its inherent design
focus on preserving details of the source image. For example, in
the first row of Fig. S8, the desired transformation–from outline
of a wolf to outline of a man–is both ambiguous and semantically
complex. In the second row, + with aerial view requires extensive
structural alterations, effectively amounting to the generation of a
completely new image. While DRFS enhances both background
preservation and alignment with target semantics, these examples
underscore fundamental limitations that are prevalent across T2I
approaches.

16

laughing face → angry face

black chairs → blue chairs

sea and house → forest and house

cat → fox

+ watercolor

young → old

bird → butterfly

+ watercolor

- strawberry

brown hair → blue hair

dog → wolf

+ smile

Paris → Boston

- glasses - beard

white bulldog → white rat

smiling → crying

lion → cat

yellow bike → red bike

Figure S6. Qualitative edits produced by our DRFS. Each pair indicates the source image (left) and edited result (right).

17

Source

DRFS

FlowEdit (SD3)

FlowEdit (Flux)

iRFDS

FireFlow

RF-Solver

RF-Inv

Direct+P2P

steak → salmon

+ plastic

tiger → dog

“road closed” sign → “bridge closed” sign

+ glass of water

+ looking at right side

Figure S7. Qualitative comparisons on images from the PIE benchmark.

Source

DRFS

FlowEdit (SD3)

FlowEdit (Flux)

iRFDS

FireFlow

RF-Solver

RF-Inv

Direct+P2P

Figure S8. Examples of failure cases from our method.

outline of a wolf → outline of a man

+ with aerial view

18

