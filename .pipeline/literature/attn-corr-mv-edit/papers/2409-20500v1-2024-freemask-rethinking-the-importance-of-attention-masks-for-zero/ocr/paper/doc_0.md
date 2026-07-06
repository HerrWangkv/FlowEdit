FreeMask: Rethinking the Importance of Attention Masks
for Zero-Shot Video Editing

Lingling Cai1, Kang Zhao2, Hangjie Yuan2,1, Yingya Zhang2, Shiwei Zhang2, Kejie Huang1*
1Zhejiang University, 2Alibaba Group

Project page: https://freemask-edit.github.io/

4
2
0
2

p
e
S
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
0
0
5
0
2
.
9
0
4
2
:
v
i
X
r
a

Abstract

Text-to-video diffusion models have made remarkable ad-
vancements. Driven by their ability to generate temporally
coherent videos, research on zero-shot video editing using
these fundamental models has expanded rapidly. To enhance
editing quality, structural controls are frequently employed in
video editing. Among these techniques, cross-attention mask
control stands out for its effectiveness and efficiency. How-
ever, when cross-attention masks are naively applied to video
editing, they can introduce artifacts such as blurring and flick-
ering. Our experiments uncover a critical factor overlooked in
previous video editing research: cross-attention masks are not
consistently clear but vary with model structure and denoising
timestep. To address this issue, we propose the metric Mask
Matching Cost (MMC) that quantifies this variability and pro-
pose FreeMask, a method for selecting optimal masks tai-
lored to specific video editing tasks. Using MMC-selected
masks, we further improve the masked fusion mechanism
within comprehensive attention features, e.g., temp, cross,
and self-attention modules. Our approach can be seamlessly
integrated into existing zero-shot video editing frameworks
with better performance, requiring no control assistance or
parameter fine-tuning but enabling adaptive decoupling of
unedited semantic layouts with mask precision control. Ex-
tensive experiments demonstrate that FreeMask achieves su-
perior semantic fidelity, temporal consistency, and editing
quality compared to state-of-the-art methods.

1

Introduction

With the growing interest in video diffusion models (Wang
et al. 2023a; Yuan et al. 2024; Ho et al. 2022), research on
video editing based on these foundational models is boom-
ing, which aims at high-performance video re-creation.
Among these editing paradigms, zero-shot video editing
has attracted considerable attention due to its efficiency
and low computational cost. Recent zero-shot video edit-
ing approaches (Bai et al. 2024; Ku et al. 2024) have lever-
aged open-source pre-trained text-to-video diffusion mod-
els (Wang et al. 2023b; Zhang et al. 2023a) to improve
temporal consistency, effectively alleviating issues like vi-
sual flickering across frames, which often occurred in earlier
image-based methods (Qi et al. 2023; Geyer et al. 2023).

To further improve editing quality, auxiliary structural
controls are often incorporated into models. These con-

*Corresponding author

Figure 1: (a) Visualization of the ’jeep’ cross-attention maps
across layers and denoising timesteps on zeroscope (Cer-
(b) TMMC of different models across
spense 2023).
timesteps. (c) LMMC of different models across layers.

trols help identify specific regions for editing, enabling pre-
cise local modifications while preserving the coherence of
unedited regions with the original video. However, existing
methods often fail to achieve desirable structural controls.
Recent related studies can be categorized into two types:
(1) those relying on external control mechanisms, and (2)
those relying on internal control mechanisms. For the first
type, methods resort to optical flow estimation (Yang et al.
2023; Liang et al. 2024), depth estimation, edge estima-
tion (Ouyang et al. 2024), or semantic segmentation (Ka-
hatapitiya et al. 2024; Esser et al. 2023). These methods
have the following drawbacks: (1) The above time-agnostic
masks may not suit all editing tasks, such as shape edit-
ing, where the edited shape does not conform to the source
shape mask. (2) These methods require external pre-trained
models, thereby introducing extra computational overhead
for inference. (3) Directly applying models designed for im-
age processing to video processing often leads to signifi-
cant artifacts (Ouyang et al. 2024; Yang et al. 2023), ne-
cessitating specialized designs and re-training (Liang et al.
2024). These shortcomings make it a non-optimal choice for
video editing. The second type of video editing that relies on
internal masks offers a more efficient solution. The iconic
(Hertz et al. 2022) has demon-
method Prompt2prompt
strated the structure control capability of the cross-attention
map. Nevertheless, naively utilizing the imprecise masks de-

11.21.41.61.822.22.42.62.8301020304050zeroscopefatezeromodelscopelavietimestepTMMC00.511.522.533.544.5501234567zeroscopefatezeromodelscopelavielayerLMMCouter layerinner layerT=0T=50（a)(b)（c) 
 
 
 
 
 
rived from cross-attention maps leads to inferior video edit-
ing results, which has been overlooked by previous research.
In response to this issue, we rethink the importance of
attention masks in zero-shot video editing and propose
FreeMask that leverages the attention masks by strategic
mask usage. FreeMask is based on two key observations il-
lustrated in Fig. 1: (1) Cross-attention maps become clearer
as denoising progresses. (2) Cross-attention maps exhibit the
most precision in the middle layer, with the outer layer be-
ing too noisy and the inner layer being too imprecise due to
low resolution. To quantify these observations, we introduce
Mask Matching Cost (MMC), an MIoU-based metric that
measures layer-wise and timestep-wise attention mask pre-
cision, referred to as LMMC and TMMC, respectively. Us-
ing these two metrics, we further design semantic-adaptive
MMC for mask usage with varying precision control, tai-
lored for different editing tasks, e.g., style translation, at-
tribute editing, and shape editing.

Moreover, most zero-shot video editing heavily relies on
the blending of the source and edited attention features (Ku
et al. 2024; Qi et al. 2023; Bai et al. 2024). Nevertheless, de-
termining the optimal blending ratio is challenging. Insuf-
ficient blending can lead to structural distortion, while ex-
cessive blending results in a completely identical video to
the original, a common issue leading to prompt misalign-
ment. To address this issue, we integrate MMC-selected
masks with masked feature blending across various attention
layer types—temporal, cross, and self-attention, as shown in
Tab 1. This comprehensive masked fusion typically elimi-
nates the need for ratio selection and significantly enhances
the editing accuracy. It is worth noting that FreeMask can be
seamlessly integrated into existing zero-shot video editing
frameworks without additional control assistance or parame-
ter fine-tuning. The extensive experiments provide evidence
of the numerous advantages FreeMask offers for zero-shot
video editing without user-specific controls.

2 Related Works

2.1 Video Editing
Recent advances in video generation have shifted from ear-
lier efforts using deep generative models like GANs (Good-
fellow et al. 2020; Tulyakov et al. 2018; Saito, Matsumoto,
and Saito 2017) to more recent diffusion models (Ho, Jain,
and Abbeel 2020; Nichol and Dhariwal 2021; Song, Meng,
and Ermon 2020), which produce higher-quality visual out-
puts. As diffusion models gain popularity, video editing
techniques rapidly evolve to harness their potential. Current
video editing methods can be broadly categorized into two
types: training-based methods and zero-shot methods. As
a consensus in many studies, video editing should satisfy the
criteria of fidelity, alignment, and quality (Xing et al. 2023).
Training-based methods enhance temporal consistency
and motion fidelity by introducing temporal layers into pre-
trained text-to-image (T2I) diffusion models (Rombach et al.
2022). These methods train on large-scale datasets for gen-
eralizability or fine-tune specific video instances for effi-
ciency. Models such as GEN-1 (Esser et al. 2023) and Video-
Composer (Wang et al. 2024) exemplify the former, while

Tune-A-Video (Wu et al. 2023), ControlVideo (Zhang et al.
2023b), and VideoP2P (Liu et al. 2024) represent the latter.
Both approaches involve high training costs and may result
in spatial detail distortion.

In contrast, zero-shot methods avoid extensive train-
ing by directly leveraging pre-trained diffusion models.
Some early works based on pre-trained T2I models un-
avoidably introduce spatiotemporal distortion, such as To-
kenflow (Geyer et al. 2023), Rerender-A-Video (Yang et al.
2023), CoDef (Ouyang et al. 2024), and FateZero (Qi et al.
2023). While some recent works significantly improved
temporal consistency by utilizing open-source conditional
video diffusion models like AnyV2V (Ku et al. 2024) and
UniEdit (Bai et al. 2024), semantic fidelity remains chal-
lenging. Zero-shot methods often struggle to balance seman-
tic fidelity and prompt alignment due to reliance on feature
fusion between source and edited videos. To alleviate the re-
strictive fusion, mask guidance is widely employed.

2.2 Mask Guidance for Video Editing
Mask guidance is an intuitive approach to facilitate strcu-
tural control in video editing. Explicit segmentation masks
enhance editing quality, as demonstrated by early works
using generative adversarial networks (Wang et al. 2018,
2019) and advanced by recent diffusion-based methods like
Text2Live (Bar-Tal et al. 2022), Pix2Video (Ceylan, Huang,
and Mitra 2023) and Object-Centric Diffusion (Kahatapitiya
et al. 2024). Despite their effectiveness, explicit masks can
be resource-intensive and constrain shape modifications.

Alternatively, cross-attention masks offer a more flexi-
ble solution. Methods like VideoP2P (Liu et al. 2024) and
FateZero (Qi et al. 2023) use cross-attention masks inspired
by Prompt2Prompt (Hertz et al. 2022) to improve spatiotem-
poral coherence while reducing reliance on external models.
Although efficient, cross-attention masks may still produce
artifacts if alignment variations are not addressed carefully.

2.3 Other Structural Guidance for Video Editing
In addition to semantic masks, other structural information
such as depth/edge maps can aid structural control. Con-
trolNet (Zhang, Rao, and Agrawala 2023) is widely used
as a training-free plug-and-play module or integrated into
video diffusion models for retraining. For training-free ap-
plications, examples include Rerender-A-Video (Yang et al.
2023), ControlVideo (Zhang et al. 2023b), and Moon-
Shot (Zhang et al. 2024). For retraining, examples are
VideoComposer (Wang et al. 2024), Gen-1 (Esser et al.
2023), and Control-A-Video (Chen et al. 2023). While
training-free methods facilitate structural editing, they of-
ten struggle with temporal consistency. Retraining methods
improve temporal coherence but are costly. Additionally,
techniques like FLATTEN (Cong et al. 2023), Rerender-A-
Video (Yang et al. 2023), CoDef (Ouyang et al. 2024), and
FlowVid (Liang et al. 2024) use optical flow for mask cre-
ation or canonical image construction. Overall, while these
structural guidance methods improve video editing by pre-
serving structure, they face challenges with shape modifica-
tions and require a balance between editing flexibility and
structural accuracy.

√

√

3 Preliminaries
Text-to-video diffusion models. Given a source video
X0 ∈ RF ×3×H×W with F frames of RGB images (height
H and width W set to 512), a source prompt P0, and an
editing prompt P1, we aim to generate an edited video X1
using text-to-video diffusion models. We encode X0 into a
latent Z0 ∈ RF ×d×h×w using an image encoder E, where d
is the latent dimension and h, w are 64. The latent Z0 can be
decoded back to (cid:98)X0 ≈ X0 using a decoder D.

(cid:17)

¯αt

√

¯αt−1

(cid:16) Zt−

1− ¯αt·ϵθ(Zt,ψ(P ),t)

(cid:113) ¯αt+1
¯αt

During inference, a 3D-Unet (Çiçek et al. 2016) ϵθ
denoises the latent variable Zt using the noise sched-
ule ¯αt and a text embedding ψ(P ) from a text en-
coder ψ. For DDIM sampling (Song, Meng, and Ermon
2020), the latent variable Zt−1 is updated at timestep t
from Zt by: Zt−1 =
+
(cid:112)1 − ¯αt−1 − σ2
t · ϵθ(Zt, ψ(P ), t), where σt denotes the
added noise, usually set to 0 for deterministic sampling. Re-
peating this process for T steps yields the final clean latent.
DDIM inversion. The reverse operation of DDIM sam-
pling (Song, Meng, and Ermon 2020), known as DDIM
inversion (Mokady et al. 2023), estimates Zt+1 from
Zt: Zt+1 =
·
ϵθ(Zt, ψ(P ), t). Repeating this process for T steps yields
the final noisy latent variable ZT , which is then used as the
initial latent for the denoising process.
Cross-attention masks in diffusion models. To ensure the
generated video aligns with the text description, the model
leverages cross-attention (Wei et al. 2020) during denoising.
Specifically, the deep spatial-temporal features of the noisy
video frame ˜Zt, are projected into a query matrix QC =
ℓQC (˜Zt) ∈ RF ×S×d′
, where S is sequence length of QC
and d′ is the embedding dimension. The text embedding is
projected into a key matrix KC = ℓKC (ψ(P )) ∈ RF ×S′×d′
and a value matrix VC = ℓVC (ψ(P )) ∈ RF ×S′×d′
using
learned linear projections ℓQC , ℓKC , ℓVC , where S′ is se-
quence length of KC and VC. The cross-attention maps are
given by:

(cid:16)(cid:113) 1
¯αt+1

(cid:113) 1
¯αt

Zt +

− 1 −

− 1

(cid:17)

AC = Softmax

(cid:33)

T

(cid:32)

QCKC
√
d′

(1)

As a whole, AC ∈ RF ×S×S′
reflects the similarity between
QC and KC, which enables correlations between text em-
bedding and semantic layout. The binary masks are obtained
by thresholding AC with a constant τ (Avrahami, Lischin-
ski, and Fried 2022; Qi et al. 2023).

4 Methodology

4.1 Method Overview
As illustrated in Fig. 2, we leverage the well-established
inversion-then-denoising pipelines (Avrahami, Lischinski,
and Fried 2022; Qi et al. 2023; Ku et al. 2024) and cached at-
tention features belonging to 3D-Unet of all inversion steps
for editing. In the pre-processing step, we first calculate
the model-dependent LMMC and TMMC metrics using the

DAVIS video dataset. During video editing, after perform-
ing DDIM inversion and before denoising, we compute the
semantic-adaptive MMC metrics to select attention masks,
as detailed inSec 4.2. During denoising, we apply our masks
to guide the fusion of different types of attention features, as
detailed in Sec 4.3.

t

4.2 Mask Matching Cost (MMC)
Key observations. As mentioned above and shown in Fig. 1
(a), we observe that the semantic clarity of cross-attention
maps is not constant but varies with model structure and
denoising timesteps. Furthermore, this structural-aware and
timestep-aware semantic clarity is more pronounced in
video diffusion models than in image diffusion models.
To quantify these observations, we define the metric Mask
Matching Cost (MMC) to identify and select masks with
precision control.
Mask candidates extraction. Before quantitative ob-
servations, we first generate mask candidates M =
(cid:8)M l
(cid:9)T −1,L−1
t=0,l=0 , where L represents the number of cross-
attention layers in the diffusion U-Net, T denotes the num-
t ∈ BF ×H×W represents the
ber of sampling steps, and M l
mask candidate at the l-th layer and timestep t. These candi-
dates are derived from cross-attention maps obtained during
the DDIM inversion steps, as illustrated in Fig. 2. Specif-
ically, for each cross-attention map, we extract the submap
corresponding to the object word p0 in the prompt P0. These
maps are then binarized using a threshold hyperparameter τ ,
as described in (Qi et al. 2023; Avrahami, Lischinski, and
Fried 2022), and reshaped to match the resolution of the in-
put video frames, resulting in the final mask candidates M.
Layer-wise and Timestep-wise Mask Matching Cost. To
quantify the structural and temporal diversity of cross-
attention maps, we introduce the Layer-wise Mask Match-
ing Cost (LMMC) and Timestep-wise Mask Matching Cost
(TMMC). We use a video dataset with dense annotations and
per-frame ground truth segmentation (DAVIS dataset (Fed-
erico Perazzi et al. 2016) for practice). For a given video
X0 from the dataset, we use the corresponding ground-
truth segmentation masks as reference masks, denoted as
M0 ∈ BF ×H×W . We then compute the Mean Intersec-
tion over Union (MIoU) between M and M0 to evaluate the
matching performance:

dl
t =

M0 ∩ M l
t
t | + |M0| − |M0 ∩ M l
t |

,

|M l
t denotes the MIoU of M l
t and M0. Then we define:
(cid:12)
(cid:12)
(cid:12)
(cid:12)
(cid:12)

l = 0, 1, . . . , L − 1

Dl =

1
dl
t

T
(cid:88)

1
T

(3)

(cid:41)

(cid:40)

t=1

(2)

where dl

DLMM C =

l∗ = argminDl∈DLMM C Dl
(4)
where DLMM C denotes the set of LMMC across layers, and
l∗ represents the layer index with minimum LMMC.
Similar to the LMMC, we define the TMMC as:

(cid:40)

DT MM C =

Dt =

1
L

L
(cid:88)

l=1

1
dl
t

(cid:12)
(cid:12)
(cid:12)
(cid:12)
(cid:12)

(cid:41)

t = 0, 1, . . . , T − 1

(5)

Figure 2: FreeMask overview. FreeMask takes source video X0 and text prompt P0 as input. During preprocessing, it stores
cross-attention maps for each timestep across all videos in the DAVIS testing dataset to calculate LMMC and TMMC. In
the inference stage, X0 and P0 are input to DDIM inversion, storing attention features at each timestep and collecting the
final latent output as the initial latent for denoising. Before denoising, masks M∗ are adaptively promoted. During denoising,
attention features are blended using masks M∗. The final latent output Z∗

0 is then decoded to produce the edited video.

t∗ = argminDt∈DT MM C Dt
(6)
where DT MM C is the set of TMMC across timsteps, and t∗
is timestep with minimum TMMC.
Rethinking cross-attention matching for video and text.
Using the designed metrics, we quantify our observations
and provide a theoretical explanation. We analyzed four
T2V models (Lavie (Wang et al. 2023b), modelscope (Wang
et al. 2023a), zeroscope (Cerspense 2023), and a pseudo-
T2V model of Fatezero (Qi et al. 2023)) with 60 prompt-
video pairs and 20 randomly selected video samples
with per-frame single instance segmentation masks from
DAVIS (Federico Perazzi et al. 2016). We found that the
clarity variety of cross-attention masks is common in video
diffusion models and systematic at the model level, mean-
ing the regularity of the variety is related to model archi-
tecture rather than input videos. The details of the key ob-
servations are illustrated in Fig. 1 (b) and (c): (1) Cross-
attention matching accuracy exhibits an inverted U-shape
with increasing layers. This discrepancy stems from that the
outer layers contain low-level spatial information while the
inner layers capture higher-level spatial information. Text
embeddings are high-level information, and the similarity
of semantic level is a prerequisite for effective video-text
matching, as the cross-attention map calculates the matric
product of the query from text embeddings and the key from
video latent. Nonetheless, semantic matching accuracy does
not equate to mask matching accuracy, as the resolution in
the innermost layer is too low, leading to higher LMMC.
(2) Matching accuracy increases with denoising timesteps.
Timesteps in the denoising process run in reverse order, with
T decreasing towards 0. Initially, high latent noise results

(cid:110)

(cid:99)M l
t

t=0,i=0

(cid:111)T −1,L−1

be the optimal masks, where (cid:99)M l

in less accurate low-level spatial information and, conse-
quently, less precise high-level semantic matching.
Semantic-adaptive Mask Matching Cost. After quan-
tifying the structure-aware and timestep-aware semantic
disparity with LMMC and TMMC separately, we se-
lect the optimal masks to guide the editing process. Let
M∗ =
t ∈
BF ×H×W represents the optimal mask at the l-th layer and
timestep t. We highlight this systematic semantic disparity
in cross-attention as an advantage of mask precision control
to meet the needs of different tasks. Time-agnostic accurate
masks are essential for tasks demanding high structural co-
herence. Conversely, time-aware (coarse-to-fine) masks are
needed for tasks like shape editing that involve structural
transformation. While previous work relies on accurate seg-
mentation masks and coarse bounding boxes for mask pre-
cision control (Xie et al. 2023), the intrinsic properties of
cross-attention can achieve this more efficiently and effec-
tively. To this end, we leverage TMMC and LMMC to de-
sign the semantic-adaptive MMC, which enables adaptively
choosing time-agnostic and time-aware masks through a de-
signed Kronecker delta function δ :

δ =

(cid:26)1
0
(cid:26)M l∗
t ,
M l∗
t∗ ,

(cid:99)M l

t =

if p0 = p1
if p0 ̸= p1

if δ = 0,
if δ = 1.

(7)

(8)

where p1 corresponds to the object in editing prompt P1. For
tasks like shape editing, p1 ̸= p0 and time-aware masks are
used for tasks requiring flexible shape changes. Otherwise,

❄CASATADDIM inversion ×Tdenoising ×T❄𝑍!𝑃"𝒟(∗)𝑍'∗𝑃'𝑍'ℰ(∗)𝑝!𝑝"storecacheMMC𝑀∗M-Fusionedited videoinput videobinarizingupdate𝑀∗5.8793.6554.1964.5613.4833.5874.0662.4572.7583.7431.8112.232LMMCTMMCpre-processing⊕𝑝!𝑝"before denoisingH×W𝑆#𝑆𝐹M-TAM-CAH×WM-SAH×Wunwarpingmask guidance❄frozen  parametersTATemp Attention SASelf Attention CACross Attention M-FusionMMCM'Mget M∗ from CAupdating blendedfeaturesgeneration pipelinemasked fusion detailsH×W𝐹𝐹𝐹𝑆##time-agnostic masks are employed for tasks demanding high
structural coherence.

(9)

4.3 Applications of Mask Guidance
Unlike previous studies that use partially masked fusion for
a subset of attention types, as shown in Tab. 1, we apply
MMC-selected masks to all major attention types to alleviate
blending over-constraint while enhancing editing quality.
Temp-attention feature blending. Temp-attention is cru-
cial for maintaining temporal motion consistency (Bai et al.
2024; Ku et al. 2024). It tracks pixel-level motion by cap-
turing relative transformations between pixels in different
frames. However, an excessive fusion of this fine-grained
motion information leads to an edited video identical to the
source video. To address the over-constraint, we use masks
to decouple the edited region within the temp-attention fea-
tures, where the batch size matches the number of input fea-
ture tokens. First, at timestep t of the denoising process, we
t ∈ BF ×H×W into:
convert the masks M∗
m∗
t = F((1 − δ)M∗
t )
where the mask M∗
t is reshaped on spatial dimension and
flattened into a two-dimensional tensor m∗ ∈ Bh′w′×F us-
ing the unwrapping function F, where h′ × w′ equals to the
batch size of temp-attention, which is also the resolution of
the image features. For tasks preserving the entire structure
like stylization, δ = 1 and m∗
t to the
bath size dimension of temp-attention:
T , Q0
T } = (1 − m∗) ⊙ {K 0
{K ∗

T }
(10)
where K 0
the source
temp-key and temp-query, the edited temp-key and temp-
query, and the blended temp-key and temp-query, respec-
tively, all of which belong to the space Rh′w′×F ×dim, and ⊙
denotes the Hadamard product.
Cross-attention feature blending. To preserve structural
details, cross-attention maps are often reweighted, refined,
or replaced with source maps (Hertz et al. 2022; Liu et al.
2024; Qi et al. 2023). Despite the efficacy, these methods
overlook the influence of neighboring function words, which
can retain some spatial information about the source ob-
ject and reduce editing accuracy, e.g., in the prompt "a jeep
driving in the countryside," the cross-attention for "a" or
"driving" may still show the "jeep" contour, impacting accu-
racy. To mitigate this issue, we introduce orthogonal masked
blending to enhance standard blending operations. We un-
warp M∗
t with Eq. 9 and blend it with the source
cross-attention before performing usual fusion operations:

t = 0. We apply m∗

T } + m∗ ⊙ {K 1

T represent

t into m∗

T , K ∗

T , K 1

T , Q∗

T , Q1

T , Q∗

T , Q1

T , Q0

(11)

A∗
C, A0

C = (1 − m∗) ⊙ A0
C, A1

C + m∗ ⊙ A1
C
where A∗
C are the blended, source and edited
cross-attentions respectively, belonging to RF × h′w′ × S′.
Self-attention feature blending. We follow the masked
self-attention feature blending approach in (Hertz et al.
2022; Qi et al. 2023; Ku et al. 2024), but extend masked self-
attention blending from original attribute and shape editing
to stylization. For stylization, masks are applied inversely,
with m∗ masking source self-attention maps. We observe

Methods

Tokenflow
Pix2Video
Rerender-A-Video
Text2Video-Zero
FateZero
CoDeF
Tune-A-Video
Video-P2P

SM TM M-SA M-CA M-TA M-L zero-shot
✗
✗
✗
✗
✗
✗
✗
✗

✓
✓
✓
✓
w/o shape
✗
✗
✗

✗
✗
✗
✗
✓
✗
✗
✓

✗
✗
✗
✗
✓
✗
✗
✗

✗
✗
✓
✓
✗
✗
✗
✓

✗
✗
✗
✗
✗
✗
✗
✗

✗
✗
✗
✗
✗
✗
✗
✗

Ours

✓

✓

✓

✓

✓

✓

✓

backbone

Stable Diffusion
SD-depth
Controlnet
Stable Diffusion
Stable Diffusion
ControlNet
Stable Diffusion
Stable Diffusion

Any T2V

Table 1: Comparision with different video editing methods.
M, SA, CA, TA, and L abbreviate masks, self-attention,
cross-attention, temporal attention, and latent, respectively.
SM and TM refer to masks that account for structural and
timestep-wise variations, respectively.

that stylization may lead to undesirable deformation in mov-
ing objects, which can be alleviated by masked self-attention
blending.

5 Experiments

5.1 Experimental Setup
Datasets and evaluation metrics. We evaluated our method
on public DAVIS (Federico Perazzi et al. 2016) videos and
20 Internet videos from pexels (Pexels 2024) depicting var-
ious moving subjects. To assess performance, we tested 8-
frame videos with a resolution of 512 × 512, using a vari-
ety of text prompts to produce different editing results for
each video. We report four metrics for quantitative com-
parison and three metrics for user study. For quantitative
comparison, we compute CLIP (Radford et al. 2021) scores
for temporal consistency (’Temp’) and video-text alignment
(’CLIP’), following (Qi et al. 2023). Additionally, we cal-
culate Masked PSNR (’M.PSNR’) and LPIPS (Zhang et al.
2018) for structure preservation, following (Liu et al. 2024).
For more detailed explanations of the metrics and annotation
process, please refer to the supplementary materials.
Implementation details. We evaluated our zero-shot video
editing approach using the pre-trained T2V model Zero-
scope (Cerspense 2023). For each source video, we perform
50 steps of DDIM inversion (Song, Meng, and Ermon 2020),
followed by generating outputs using DDIM deterministic
sampling (Song, Meng, and Ermon 2020) with classifier-
free guidance (Ho and Salimans 2022) at a scale of 7.5. This
process takes 1 minute on an NVIDIA A100 GPU. During
sampling, attention features are fused with selected masks.
The fusion strategies and masks are tailored to specific tasks
like stylization, attribute editing and shape editing.

5.2 Comparison of Video Editing
Qualitative comparison results. We compare FreeMask
with state-of-the-art methods, including FateZero (Qi et al.
2023), TokenFlow (Geyer et al. 2023), ControlVideo (Zhang
et al. 2023b) using optimized depth and edge masks, and
AnyV2V (Ku et al. 2024) leveraging I2V model. Addition-
ally, we compared it with fine-tuned methods like Tune-A-
Video (Wu et al. 2023) and Video-P2P (Liu et al. 2024).

Figure 3 presents the comparison results. For the styl-
ization task (first column), our method aligns texture and

Figure 3: Comparison results with several state-of-the-art approaches on three distinct tasks: stylization, attribute editing, and
shape editing.

OursTokenflowTune-A-VideoVideo P2Pa white fox sitting in the grass snowUkiyo-e style painting of a giraffe on the grasslandagirl bear jumping on the bedStyle TranslationAttribute EditingShape EditingOriginal VideoFateZeroAnyV2VPromptDepth MaskEdge MaskFigure 4: Ablation experiments. The experiments use Zeroscope (Cerspense 2023) as the base model and are conducted on a
shape-editing task that changes a Jeep into a Porsche car. In these experiments. (a) is the original input video; (b) shows results
using the latent output from DDIM inversion as the initial latent; (c) represents the fusion of self-attention based on (b); (d)
involves the fusion of masked self-attention based on (b). Similar logic applies to other sub-captions.

Method

Quantitative Comparison

User Study

Temp↑ CLIP↑ M.PSNR↑ LPIPS↓ Edit↑ Image↑ Quality↑

0.937
FateZero
0.941
Tokenflow
0.923
Video-P2P
0.928
Tune-A-Video
0.916
ControlVideo
0.921
AnyV2V
FateZero + MMC 0.939

0.278
0.273
0.284
0.285
0.281
0.271
0.279

Ours

0.952

0.282

22.72
25.41
18.71
17.31
18.55
18.23
23.25

25.94

0.383
0.381
0.508
0.514
0.539
0.497
0.381

0.366

6.12
6.88
5.22
5.14
7.99
5.96
6.55

7.68

8.96
9.01
5.92
5.88
6.67
6.74
8.97

9.23

7.12
7.56
7.35
7.43
7.12
7.08
7.18

8.90

Table 2: Quantitative comparison and user study results.

color with the prompt "Ukiyo-e style painting" while main-
taining high structural and temporal coherence. Other meth-
ods struggled with content retention and detail preservation,
particularly for moving objects in the middle of the video.
In the attribute editing task (second column), our method
excels by transforming grass into snowy grass according to
the prompt "snow" while preserving the fine details of the
grass blades. For the shape editing task (third column), our
zero-shot method successfully changes the shape to match
the prompt "bear" while retaining the original structure, mo-
tion, and facial expressions. Other zero-shot methods had
difficulty with object motion and consistency. Although fine-
tuned methods performed well, they required fine-tuning
and still struggled with preserving motion details.
Quantitative comparison and user study results. As
shown in Tab 2, our method significantly outperforms others
in temporal consistency, video-text alignment and structure
preservation in quantitative comparison, and demonstrates
superior performance in editing accuracy, image quality, and
temporal consistency in user studies. Please refer to the sup-
plementary materials for details.

5.3 Ablation Study

Effect of individual cost of MMC. As shown in Fig. 4, (i)
demonstrates mask-guided fusion without TMMC, leading
to rigid transitions from ’Jeep’ to ’Porsche’ and unnatural
changes, particularly in the tailstock. (j) shows mask-guided
fusion without LMMC, resulting in noticeable distortion of
structural details, especially in small objects.

Figure 5: Extension results on shape editing.

Effect of MMC on different fusion mechanisms. We fur-
ther investigate the design of mask guidance in the fu-
sion of different features. As indicated in Fig. 4, blending
masked attentions (including temporal, self, and cross at-
tentions) effectively decouples unedited attributes (dynamic
information in temporal attention, structure information in
self-attention, and boundary information in cross-attention).

5.4 Extending FreeMask to Other Methods
Qualitative Results. We tested our mask selection using
MMC metrics on FateZero (Qi et al. 2023), a zero-shot video
editing model based on a flattened text-to-image framework
with masked self-attention for shape editing. As shown in
Fig. 5, MMC-selected masks enhance structural details, es-
pecially around moving objects, while the original masks
cause flickering due to suboptimal masking.
Quantitative results. As shown in Tab. 2, we compare
FateZero (Qi et al. 2023) before and after adding MMC-
selected masks quantitatively and can find it helps with
temporal consistency and image editing quality. Additional
comparisons, ablation, extension studies and full videos are
available in the supplementary materials.

6 Conclusion
Despite the efficacy of cross-attention mask controls in im-
age editing, naively utilizing them leads to inferior video
editing results. We identify that these issues stem from se-
mantic timestep-wise and model layer-wise variations in

(a): input video(b): (a)+DDIM inversion(c): (b)+SA(d): (b)+ M-SA(e): (b)+TA(f): (b)+M-TA(g): (d)+(f)+CA(h): (d)+(f)+M-CA(i): w/o TMMC(j): w/o SMMCprompt: a silver Jeep Porsche car driving down a curvy road in the countryside(b) Fatezero(c) Fatezero+MMC(a) original videoprompt: a silver Jeep Porsche car driving down a curvy road in the countrysidecross-attention maps. We leverage the systematic varieties
and propose FreeMask that selects optimal masks for more
comprehensive feature blending, alleviating semantic dis-
parity and blending over-constraints, improving semantic
clarity, and reducing artifacts for various video editing tasks.

References
Avrahami, O.; Lischinski, D.; and Fried, O. 2022. Blended
diffusion for text-driven editing of natural images. In Pro-
ceedings of the IEEE/CVF conference on computer vision
and pattern recognition, 18208–18218.
Bai, J.; He, T.; Wang, Y.; Guo, J.; Hu, H.; Liu, Z.; and
Bian, J. 2024. Uniedit: A unified tuning-free framework
for video motion and appearance editing. arXiv preprint
arXiv:2402.13185.
Bar-Tal, O.; Ofri-Amar, D.; Fridman, R.; Kasten, Y.; and
Dekel, T. 2022. Text2live: Text-driven layered image and
video editing. In European conference on computer vision,
707–723. Springer.
Cerspense. 2023. ZeroScope v2 - 576w.
Ceylan, D.; Huang, C.-H. P.; and Mitra, N. J. 2023.
Pix2video: Video editing using image diffusion. In Proceed-
ings of the IEEE/CVF International Conference on Com-
puter Vision, 23206–23217.
Chen, W.; Ji, Y.; Wu, J.; Wu, H.; Xie, P.; Li, J.; Xia, X.; Xiao,
X.; and Lin, L. 2023. Control-a-video: Controllable text-
to-video generation with diffusion models. arXiv preprint
arXiv:2305.13840.
Çiçek, Ö.; Abdulkadir, A.; Lienkamp, S. S.; Brox, T.; and
Ronneberger, O. 2016. 3D U-Net: learning dense volumet-
ric segmentation from sparse annotation. In Medical Image
Computing and Computer-Assisted Intervention–MICCAI
2016: 19th International Conference, Athens, Greece, Octo-
ber 17-21, 2016, Proceedings, Part II 19, 424–432. Springer.
Cong, Y.; Xu, M.; Simon, C.; Chen, S.; Ren, J.; Xie, Y.;
Perez-Rua, J.-M.; Rosenhahn, B.; Xiang, T.; and He, S.
2023. Flatten: optical flow-guided attention for consistent
text-to-video editing. arXiv preprint arXiv:2310.05922.
Esser, P.; Chiu, J.; Atighehchian, P.; Granskog, J.; and Ger-
manidis, A. 2023.
Structure and content-guided video
In Proceedings of the
synthesis with diffusion models.
IEEE/CVF International Conference on Computer Vision,
7346–7356.
Federico Perazzi, J. P.-T.; McWilliams, B.; Gool, L. V.;
Gross, M.; and Sorkine-Hornung, A. 2016. A Benchmark
Dataset and Evaluation Methodology for Video Object Seg-
mentation. In The IEEE Conference on Computer Vision and
Pattern Recognition (CVPR).
Geyer, M.; Bar-Tal, O.; Bagon, S.; and Dekel, T. 2023. To-
kenflow: Consistent diffusion features for consistent video
editing. arXiv preprint arXiv:2307.10373.
Goodfellow, I.; Pouget-Abadie, J.; Mirza, M.; Xu, B.;
Warde-Farley, D.; Ozair, S.; Courville, A.; and Bengio, Y.
2020. Generative adversarial networks. Communications of
the ACM, 63(11): 139–144.

Hertz, A.; Mokady, R.; Tenenbaum, J.; Aberman, K.;
Pritch, Y.; and Cohen-Or, D. 2022. Prompt-to-prompt im-
arXiv preprint
age editing with cross attention control.
arXiv:2208.01626.
Ho, J.; Chan, W.; Saharia, C.; Whang, J.; Gao, R.; Gritsenko,
A.; Kingma, D. P.; Poole, B.; Norouzi, M.; Fleet, D. J.; et al.
2022. Imagen video: High definition video generation with
diffusion models. arXiv preprint arXiv:2210.02303.
Ho, J.; Jain, A.; and Abbeel, P. 2020. Denoising diffusion
probabilistic models. Advances in neural information pro-
cessing systems, 33: 6840–6851.
Ho, J.; and Salimans, T. 2022. Classifier-free diffusion guid-
ance. arXiv preprint arXiv:2207.12598.
Kahatapitiya, K.; Karjauv, A.; Abati, D.; Porikli, F.; Asano,
Y. M.; and Habibian, A. 2024. Object-centric diffusion for
efficient video editing. arXiv preprint arXiv:2401.05735.
Khachatryan, L.; Movsisyan, A.; Tadevosyan, V.; Hen-
schel, R.; Wang, Z.; Navasardyan, S.; and Shi, H. 2023.
Text2video-zero: Text-to-image diffusion models are zero-
shot video generators. In Proceedings of the IEEE/CVF In-
ternational Conference on Computer Vision, 15954–15964.
Ku, M.; Wei, C.; Ren, W.; Yang, H.; and Chen, W. 2024.
Anyv2v: A plug-and-play framework for any video-to-video
editing tasks. arXiv preprint arXiv:2403.14468.
Liang, F.; Wu, B.; Wang, J.; Yu, L.; Li, K.; Zhao, Y.; Misra,
I.; Huang, J.-B.; Zhang, P.; Vajda, P.; et al. 2024. Flowvid:
Taming imperfect optical flows for consistent video-to-video
synthesis. In Proceedings of the IEEE/CVF Conference on
Computer Vision and Pattern Recognition, 8207–8216.
Liu, S.; Zhang, Y.; Li, W.; Lin, Z.; and Jia, J. 2024. Video-
p2p: Video editing with cross-attention control. In Proceed-
ings of the IEEE/CVF Conference on Computer Vision and
Pattern Recognition, 8599–8608.
Mokady, R.; Hertz, A.; Aberman, K.; Pritch, Y.; and Cohen-
Or, D. 2023. Null-text inversion for editing real images
In Proceedings of the
using guided diffusion models.
IEEE/CVF Conference on Computer Vision and Pattern
Recognition, 6038–6047.
Nichol, A.; and Dhariwal, P. 2021.
Improved Denois-
ing Diffusion Probabilistic Models. Cornell University -
arXiv,Cornell University - arXiv.
Ouyang, H.; Wang, Q.; Xiao, Y.; Bai, Q.; Zhang, J.; Zheng,
K.; Zhou, X.; Chen, Q.; and Shen, Y. 2024. Codef: Content
deformation fields for temporally consistent video process-
ing. In Proceedings of the IEEE/CVF Conference on Com-
puter Vision and Pattern Recognition, 8089–8099.
Pexels. 2024. Pexels Stock Photos. https://www.pexels.com.
[Accessed: 2024-08-05].
Pont-Tuset, J.; Perazzi, F.; Caelles, S.; Arbeláez, P.; Sorkine-
Hornung, A.; and Gool, L. 2017. The 2017 DAVIS Chal-
lenge on Video Object Segmentation. Cornell University -
arXiv,Cornell University - arXiv.
Qi, C.; Cun, X.; Zhang, Y.; Lei, C.; Wang, X.; Shan,
Y.; and Chen, Q. 2023. Fatezero: Fusing attentions for
In Proceedings of the
zero-shot text-based video editing.
IEEE/CVF International Conference on Computer Vision,
15932–15942.

Yang, S.; Zhou, Y.; Liu, Z.; and Loy, C. C. 2023. Rerender a
video: Zero-shot text-guided video-to-video translation. In
SIGGRAPH Asia 2023 Conference Papers, 1–11.
Yuan, H.; Zhang, S.; Wang, X.; Wei, Y.; Feng, T.; Pan,
Y.; Zhang, Y.; Liu, Z.; Albanie, S.; and Ni, D. 2024.
In-
structVideo: instructing video diffusion models with human
feedback. In Proceedings of the IEEE/CVF Conference on
Computer Vision and Pattern Recognition, 6463–6474.
Zhang, D. J.; Li, D.; Le, H.; Shou, M. Z.; Xiong, C.; and Sa-
hoo, D. 2024. Moonshot: Towards controllable video gener-
ation and editing with multimodal conditions. arXiv preprint
arXiv:2401.01827.
Zhang, L.; Rao, A.; and Agrawala, M. 2023. Adding condi-
tional control to text-to-image diffusion models. In Proceed-
ings of the IEEE/CVF International Conference on Com-
puter Vision, 3836–3847.
Zhang, R.; Isola, P.; Efros, A. A.; Shechtman, E.; and Wang,
O. 2018. The unreasonable effectiveness of deep features as
a perceptual metric. In Proceedings of the IEEE conference
on computer vision and pattern recognition, 586–595.
Zhang, S.; Wang, J.; Zhang, Y.; Zhao, K.; Yuan, H.; Qin,
Z.; Wang, X.; Zhao, D.; and Zhou, J. 2023a.
I2vgen-xl:
High-quality image-to-video synthesis via cascaded diffu-
sion models. arXiv preprint arXiv:2311.04145.
Zhang, Y.; Wei, Y.; Jiang, D.; Zhang, X.; Zuo, W.; and Tian,
Q. 2023b. Controlvideo: Training-free controllable text-to-
video generation. arXiv preprint arXiv:2305.13077.

Radford, A.; Kim, J.; Hallacy, C.; Ramesh, A.; Goh, G.;
Agarwal, S.; Sastry, G.; Amanda, A.; Mishkin, P.; Clark, J.;
Krueger, G.; and Sutskever, I. 2021. Learning Transferable
Visual Models From Natural Language Supervision. Cor-
nell University - arXiv,Cornell University - arXiv.
Rombach, R.; Blattmann, A.; Lorenz, D.; Esser, P.; and Om-
mer, B. 2022. High-resolution image synthesis with latent
diffusion models. In Proceedings of the IEEE/CVF confer-
ence on computer vision and pattern recognition, 10684–
10695.
Saito, M.; Matsumoto, E.; and Saito, S. 2017. Temporal gen-
erative adversarial nets with singular value clipping. In Pro-
ceedings of the IEEE international conference on computer
vision, 2830–2839.
Simonyan, K.; and Zisserman, A. 2014. Very deep convo-
lutional networks for large-scale image recognition. arXiv
preprint arXiv:1409.1556.
Song, J.; Meng, C.; and Ermon, S. 2020. Denoising Diffu-
sion Implicit Models. arXiv: Learning,arXiv: Learning.
Tulyakov, S.; Liu, M.-Y.; Yang, X.; and Kautz, J. 2018.
Mocogan: Decomposing motion and content for video gen-
eration. In Proceedings of the IEEE conference on computer
vision and pattern recognition, 1526–1535.
Wang, J.; Yuan, H.; Chen, D.; Zhang, Y.; Wang, X.; and
Zhang, S. 2023a. Modelscope text-to-video technical report.
arXiv preprint arXiv:2308.06571.
Wang, T.-C.; Liu, M.-Y.; Tao, A.; Liu, G.; Kautz, J.; and
Catanzaro, B. 2019. Few-shot video-to-video synthesis.
arXiv preprint arXiv:1910.12713.
Wang, T.-C.; Liu, M.-Y.; Zhu, J.-Y.; Liu, G.; Tao, A.; Kautz,
J.; and Catanzaro, B. 2018. Video-to-video synthesis. arXiv
preprint arXiv:1808.06601.
Wang, X.; Yuan, H.; Zhang, S.; Chen, D.; Wang, J.; Zhang,
Y.; Shen, Y.; Zhao, D.; and Zhou, J. 2024. Videocomposer:
Compositional video synthesis with motion controllability.
Advances in Neural Information Processing Systems, 36.
Wang, Y.; Chen, X.; Ma, X.; Zhou, S.; Huang, Z.; Wang,
Y.; Yang, C.; He, Y.; Yu, J.; Yang, P.; et al. 2023b. Lavie:
High-quality video generation with cascaded latent diffusion
models. arXiv preprint arXiv:2309.15103.
Wei, X.; Zhang, T.; Li, Y.; Zhang, Y.; and Wu, F. 2020.
Multi-Modality Cross Attention Network for Image and
In 2020 IEEE/CVF Conference on
Sentence Matching.
Computer Vision and Pattern Recognition (CVPR).
Wu, J. Z.; Ge, Y.; Wang, X.; Lei, S. W.; Gu, Y.; Shi, Y.; Hsu,
W.; Shan, Y.; Qie, X.; and Shou, M. Z. 2023. Tune-a-video:
One-shot tuning of image diffusion models for text-to-video
generation. In Proceedings of the IEEE/CVF International
Conference on Computer Vision, 7623–7633.
Xie, S.; Zhang, Z.; Lin, Z.; Hinz, T.; and Zhang, K. 2023.
Smartbrush: Text and shape guided object inpainting with
diffusion model. In Proceedings of the IEEE/CVF Confer-
ence on Computer Vision and Pattern Recognition, 22428–
22437.
Xing, Z.; Feng, Q.; Chen, H.; Dai, Q.; Hu, H.; Xu, H.; Wu,
Z.; and Jiang, Y.-G. 2023. A survey on video diffusion mod-
els. arXiv preprint arXiv:2310.10647.

Appendix
In this appendix, we first discuss additional experiment de-
tails (Appendix A), including details of quantitative and hu-
man evaluations, additional ablation, comparison, and exten-
sion results. We then discuss limitations and potential future
work.

A Additional Experiment Details

A.1 Quantitative and Human Evaluations
We evaluate FreeMask with 4 quantitative metrics, includ-
ing Temporal Consistency (’Temp’), Clip Score (’Clip’),
Masked PSNR (’M.PSNR’), and Perceptual Similarity
(’LPIPS’) and 3 metrics for user study, including Text Align-
ment (’Edit’), Image Fidelity (’Img’) and Temporal Consis-
tency and Realism (’Quality’).
CLIP scores. We choose the official ViT-Large-Patch 14
CLIP model and use the output logits as the CLIP Score
output. For Clip Score, we calculate the average cosine sim-
ilarity between CLIP (Radford et al. 2021) image embed-
dings of all frames and the CLIP text embedding of the edit
prompt. For Temporal Consistency, we calculate the average
cosine similarity between CLIP (Radford et al. 2021) image
embeddings of consecutive frames of edited videos.
Masked PSNR &LPIPS. To evaluate the structural preser-
vation, we calculate the Masked PSNR following (Liu et al.
2024), but the annotation process is a little different with
VideoP2P (Liu et al. 2024). Masked PSNR measures the
low-level pixel distance in unedited regions. In our exper-
iments, for tasks like stylization that includes global texture
and color change but preserves all structure details, we re-
gard all-region for Masked PSNR; for tasks like attribute
and shape editing that include local editing, we regard the
unedited region for Masked PSNR. For this calculation, we
use 10 videos from DAVIS (Pont-Tuset et al. 2017) and em-
ploy 30 prompts for stylization, attribute editing, and shape
editing. Then, we use the pre-semantic segmentation anno-
tations M from DAVIS (Pont-Tuset et al. 2017) and calculate
M ∗ = ¬M to precisely locate the unedited region and cal-
culate the PSNR of the edited video X1 and the source video
X0:

M.P SN R(X1, X0) = P SN R(B(X1, M ∗), B(X1, M ∗)
(12)
where B(. . . ) is the binary operation with a threshold of
0.3. For LIPIS, we follow (Zhang et al. 2018) and apply the
standard VGG (Simonyan and Zisserman 2014) for feature
extraction.
User Study. We conducted a user study by distributing a
form to users to visually compare our method with other
methods. For Text Alignment, we asked users if the edited
videos were aligned with the editing prompt, especially the
edited region. For Image Fidelity, we asked users if the
unedited regions of edited videos were coherent with the
original video. For Quality, we asked users the temporal con-
sistency and realism quality (especially less flickering and
smoother edge of edited and edited regions). We collect the
results of the quantitative study, including 30 pairwise and

another 6 internet videos from pexels (Pexels 2024) with 5
prompts separately, totaling 60 pairwise comparisons. And
we distribute it to 20 Internet users, totaling 1200 compari-
son responses. The score scale ranges from 0 to 10, with 10
being the highest, satisfying the criteria. For each method,
we exclude the highest and lowest scores for each video-text
pair and calculate the average of the remaining scores to ob-
tain the final score for that method on this metric.

A.2 More Experiment Setting Details.
The experiments were conducted using PyTorch version 2.1,
CUDA version 1.18 and Python 3.11. Computational re-
sources included an NVIDIA A100 GPU with 80GB mem-
ory. For hyperparameters, our proposed design includes
four key hyperparameters: αs ∈ [1, T ], αc ∈ [1, T ], αt ∈
[1, T ] represent the final timestep for masked blending of
self-attention, cross-attention and temp-attention separately.
Lower α values indicate greater integration of inversion at-
tention. As mentioned in the paper, we avoid tedious hy-
perparameter tuning through comprehensive masked fusion,
setting αs, αc, αt all to 0.99. In addition, we adopt hyperpa-
rameter τ that thresholds attention masks as 0.3 following
(Qi et al. 2023).

A.3 Additional Comparison Results
Comparision results with other state-of-the-art meth-
ods. We present comparison results excluded from the
main text due to space limitations. We also compare
FreeMask with Text2Video-Zero (Khachatryan et al. 2023)
and pix2video (Ceylan, Huang, and Mitra 2023), as shown
in Fig 7. The results show that we perform better than these
two tasks regarding overall video quality, prompt alignment,
and temporal consistency.
Additional video visualization. To show the extra benefits
of FreeMask compared to the method only based on Text-to-
video models and DDIM inversion, we present more video
results in Fig 6. Using only the T2V model and DDIM in-
version gets good temporal consistency, but it often cap-
tures only coarse-grained actions and semantic structures,
which can lead to suboptimal detail representation. With our
method, both temporal details and semantic nuances are sig-
nificantly enhanced. For more video examples, please refer
to the video file ’FreeMask.mp4’ in our supplementary ma-
terials.

A.4 Additional Ablation Results
Ablation study of TMMC on stylization. We conducted
additional ablation experiments on the stylization task to
verify the effectiveness of our semantic-adaptive MMC, par-
ticularly in how TMMC is used to select masks as shown in
Fig 10, (a) using the same time-aware mask as in shape edit-
ing resulted in structural distortion in the background due
to mask inaccuracies. In contrast, (b) using a time-agnostic
mask significantly reduced the background distortion. These
results demonstrate the necessity and effectiveness of the
semantic-adaptive MMC in the stylization task.
Ablation study of masked latent fusion with FreeMask.
Because latent blending is commonly used in video editing

and space is limited, we discuss it in this appendix. Here,
we apply our MMC-selected mask to the masked fusion of
latent outputs of early denoising sampling steps. As is shown
in Fig 10, masked latent blending improves details (such as
car headlights in videos), but note that excessive blending
may reduce editability, being identical to the original video.

A.5 Additional Extension Results
Extension results on other T2V base model. To validate
the generalizability of our approach across various text-to-
video (T2V) models, we tested it on Lavie, Modelscope, and
Zeroscope, all of which extend from image diffusion models
with integrated Temporal Layers (including temporal convo-
lutional layers and temporal attention layers). As shown in
Fig 8, despite differences in training strategies and data qual-
ity that affect the generative capabilities of these models, our
method consistently improves video editing quality, particu-
larly in aligning edited videos with prompts, while enhanc-
ing temporal consistency and structural fidelity, demonstrat-
ing broad applicability across T2V models.

B Limitations and Future Work
Our method encounters challenges when applied to video
editing tasks involving multiple objects moving along differ-
ent trajectories, as shown in Fig 11. There are two primary
reasons for this limitation. First, the base model may not
be sufficiently robust in handling complex motion patterns
in such videos. Second, beyond mask-based guidance, ad-
ditional motion information might be necessary to enhance
and guide the editing process.

Furthermore, our current approach focuses on appearance
editing without addressing motion editing. At present, zero-
shot motion editing lacks satisfactory results and often re-
quires the integration of additional motion information for
effective guidance. As such, motion editing is not within the
scope of our current work.

Addressing these limitations will be the focus of our
future research, with particular attention to improving the
model’s capacity for handling complex motion information
and exploring the integration of motion cues to enhance the
editing process.

Figure 6: Additional video visualization comparing with baseline.

Figure 7: Additional comparative experimental results with several state-of-the-art approaches on three distinct tasks: styliza-
tion, attribute editing, and shape editing.

originalbaseline (T2V+DDIM inversion)ours(a) stylization+ Van Gogh style cat →tiger(b) shape edtinggrass → snowy grass+ Ukiyo-e style paintingOriginal Videopix2videoText2Video-ZeroOursgirl → bear(a) stylization(b) attribute editing(c) shape editingFigure 8: Extension experiments on different T2V models: on Lavie (Wang et al. 2023b), Modelscope (Wang et al. 2023a) and
Zeroscope (Cerspense 2023) specifically, and Zeroscope is mainly adopted in our qualitative and quantitative evaluations.

+ Watercolor style paintingwhite fox → gray wolforiginalLaview/o FreeMaskLaview/ FreeMaskModelscopew/o FreeMaskModelscopew/ FreeMaskZeroscopew/o FreeMaskZeroscopew/ FreeMaskFigure 9: Ablation study of TMMC on stylization (on Mod-
elscope (Wang et al. 2023a)). The prompt is ’Van Gogh style
painting of a silver jeep driving in the countryside.’

Figure 10: Ablation results on latent blending ( on Mod-
elscope (Wang et al. 2023a)). The prompt is ’Watercolor
style painting of a silver jeep driving in the countryside.’
(a) shows stylization with masked attention blending, the
quality of dynamic details is improved but not coherent with
the original video, and the background appears blurring. (b)
shows stylization with masked attention and latent output
blending. The detail coherence is much improved, and back-
ground details are enriched.

Figure 11: Limitation. The hot air balloons move to the
right in the video clip while a woman walks forward, all
captured through a tilt-shift photography technique. In such
complex multi-object dynamic scenes, the edited video can
only retain information about certain moving objects, such
as focusing on the motion of the main subject, the woman,
while neglecting background elements. Consequently, some
semantic meaning and motion details are lost.

(a)(b)originaloriginal(a)(b)+ Watercolor Style Painting Chinese Ink style painting of a woman walking towards a busOriginal Video