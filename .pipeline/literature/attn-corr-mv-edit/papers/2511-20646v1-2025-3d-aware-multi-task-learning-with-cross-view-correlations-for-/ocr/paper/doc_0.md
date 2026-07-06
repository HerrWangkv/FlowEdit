5
2
0
2

v
o
N
5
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
6
4
6
0
2
.
1
1
5
2
:
v
i
X
r
a

3D-Aware Multi-Task Learning with Cross-View Correlations
for Dense Scene Understanding

Xiaoye Wang♣* Chen Tang♢ Xiangyu Yue♢ Wei-Hong Li♠†
♣University of Cambridge ♢The Chinese University of Hong Kong ♠University of Bristol
(cid:135) github.com/WeiHongLee/CrossView3DMTL

Figure 1. Comparison between standard MTL and our 3D-aware MTL framework. (a) Standard MTL relies solely on 2D per-
pixel supervision, while (b) our approach incorporates geometric consistency through a lightweight cross-view module (CvM). (c) Using
DINOv3 [55] as the encoder, standard MTL (top) shows cross-view ambiguities (highlighted by arrows), e.g., inconsistent curtain segmen-
tation, leading to reduced inter-task coherence. In contrast, our method yields more consistent predictions across both views and tasks.

Abstract

1. Introduction

This paper addresses the challenge of training a single net-
work to jointly perform multiple dense prediction tasks,
such as segmentation and depth estimation, i.e., multi-task
learning (MTL). Current approaches mainly capture cross-
task relations in the 2D image space, often leading to un-
structured features lacking 3D-awareness. We argue that
3D-awareness is vital for modeling cross-task correlations
essential for comprehensive scene understanding. We pro-
pose to address this problem by integrating correlations
across views, i.e., cost volume, as geometric consistency in
the MTL network. Specifically, we introduce a lightweight
Cross-view Module (CvM), shared across tasks, to exchange
information across views and capture cross-view correla-
tions, integrated with a feature from MTL encoder for multi-
task predictions. This module is architecture-agnostic and
can be applied to both single and multi-view data. Extensive
results on NYUv2 and PASCAL-Context demonstrate that
our method effectively injects geometric consistency into ex-
isting MTL methods to improve performance.

*Work done while Xiaoye was an intern with Wei-Hong.
†Corresponding Author

One central focus of multi-task learning (MTL) in computer
vision [60] is to jointly solve multiple visual tasks within a
single network. By sharing the majority of model param-
eters, MTL models effectively reduce computational cost
and memory capacity while exploiting cross-task inductive
biases [8, 32, 60, 75]. This multi-task collaborative frame-
work resonates deeply with a variety of real-world appli-
cations [75], such as robotic automation, where depth es-
timation and spatial awareness for obstacle avoidance are
combined with semantic segmentation and other scene un-
derstanding tasks for object localization [1].

However, building an MTL model that performs con-
sistently well for all desired tasks remains a challenging
problem as it requires the MTL model to maintain a good
balance between shared and task-specific features [32].
Modern deep learning-based MTL methods have explore
various architectures innovations to address this: Liu et
al. [37] introduce task-specific attention modules with a
fully shared feature encoder for more flexible feature shar-
ing; Vandenhende et al. [60] and Bruggemann et al. [60]
design cross-task attention modules to capture inter-task re-

1

❌NoCross-viewConsistency❌Noisy Inter-task Relations✅ EnableGeometric Consistency✅ MTLArchitecture-agnosticMTLModelMTLModelCross-view Correlation(b) Ours:3D-aware MTL(a) Standard MTL MethodsCross-viewModule(CvM)mapping input views to desired tasks(c) Multi-task Predictions of Two ViewsView 1Results of Standard MTL MethodsView 2View 1View 2Results of Our 3D-aware MTL with Cross-view Correlations Input imagesDepthSegmentationBoundaryNormal 
 
 
 
 
 
lations from multi-scale features; Recent transformer-based
methods have advanced MTL through techniques such as
high-resolution multi-scale decoding [71], prompt learn-
ing [63, 72], task-specific experts [15, 18, 69, 73] and multi-
teacher knowledge distillation [23, 42, 48].

Despite advancements, most existing MTL methods
predominantly rely on mapping 2D images to high-
dimensional features and per-pixel supervision (as shown
in Fig. 1 (a)), resulting in unstructured features. This un-
structured feature space, coupled with a lack of explicit
mechanisms for modeling spatial consistency, can lead to
noisy inter-task relations and degraded performance [32,
81] (Fig. 1 (c) top).
In response, pioneering work like
3DMTL [32] explores integrating 3D regularization into
MTL by proposing a structured 3D-aware regularizer that
projects shared features into a 3D feature space and de-
codes multiple tasks via differentiable rendering. Another
approach, MuvieNeRF [81] recasts multi-task dense predic-
tion as multi-view synthesis, embedding both cross-view
and cross-task attention within a NeRF [44] backbone to
synthesize multiple scene properties. However, despite uti-
lizing multi-view data for 3D-awareness via feature projec-
tion and rendering, 3DMTL [32] does not directly extract
and integrate multi-view geometric cues into its shared rep-
resentations. Meanwhile, MuvieNeRF [81] requires multi-
view data and camera parameters during inference, which
limits its scalability for real-world MTL applications.

On the other hand, recent work on multi-view scene
reconstruction, such as VGGT [61], MVSplat [12], and
DepthSplat [67], demonstrates the success of leverag-
ing multiple views for building robust 3D representa-
tions. MVSplat [12] effectively reconstructs high-fidelity
3D scenes by efficiently processing sparse multi-view im-
ages with 3D Gaussian Splatting. Complementing this,
DepthSplat [67] integrates depth information from a pre-
trained depth estimation model with Gaussian Splatting to
achieve superior 3D reconstruction quality. VGGT [61]
leverages a unified Transformer architecture enhanced with
visual geometry grounding to improve 3D understanding
from multi-view inputs and multiple downstream 3D tasks.
However, these methods primarily focus on scene recon-
struction or 3D representation and are not directly designed
to enhance multi-task learning that jointly performs multi-
ple dense prediction tasks from single view image input, in-
cluding depth estimation, boundary detection, surface nor-
mal estimation, and semantic segmentation, making their
integration into MTL unclear. This leads us to a critical
question for current MTL frameworks:

Can we introduce cross-view correlations into MTL to
ensure high geometric consistency across vision tasks?

Motivated by this insight, we propose a 3D-aware multi-
task learning framework that tightly integrates the design

principles of MTL and 3D reconstruction, as shown in
Fig. 1 (b). Our approach augments monocular multi-task
learning feature encoder with multi-view geometric cues via
a dedicated geometric pathway, which we term the Cross-
view Module (CvM), allowing the model to learn represen-
tations that are simultaneously task-aligned and geometry-
aware (Fig. 1 (c)). The CvM consists of three sequen-
(i) a spatial-aware encoder for extract-
tial components:
ing geometric and spatial primitives, (ii) a multi-view trans-
former that ingests these encoded features for relational in-
teractions, and (iii) a cost volume module that reconstructs
cross-view correlations as a geometric representation. Cru-
cially, the spatial-aware encoder operates independently of
the main monocular MTL pathway, allowing it to leverage
strong inductive biases for spatial locality to explicitly cap-
ture geometry-rich cues. Its features are then passed into
the multi-view transformer, where intra- and cross-view at-
tention forge robust geometry-aware representations, cul-
minating in the construction of a cost volume that estab-
lishes dense correspondence across views. These 3D-aware
features complement the original monocular MTL features
and are concatenated with them before being passed into
lightweight, task-specific decoder heads. Our method sup-
ports both MTL training on multi-view data (or video in-
puts) and single-view, while only a single image is needed
for inference, making it broadly applicable in practice.

To summarize, our main contributions are as follows:
• Unlike prior work that primarily focuses on learning di-
rect mappings between input images and desired task
ground-truths, we propose to enable 3D-aware MTL by
integrating cross-view correlation, i.e., cost volume, as a
geometric consistency into multi-task learning through an
introduced multi-view module.

• Our method is architecture-agnostic, allowing seamless
plugged into various existing MTL architectures to en-
hance their performance.

• Our approach is applicable to both single and multi-view
data during training, yet requires only a single image for
inference, eliminating the need for camera parameters at
deployment.

• Extensive experimental results demonstrate the effective-
ness and superiority of our proposed 3D-aware multi-task
learning framework on standard NYUv2 and PASCAL-
Context benchmarks.

2. Related Work

2.1. Multi-task Learning

Multi-task Learning (MTL) [8] aims at learning a single
network that jointly estimates accurate predictions for mul-
tiple desired tasks. Recent research of multi-task learn-
ing in computer vision can be broadly divided into two
categories [49, 60]. The first group aims at addressing

2

the unbalanced optimization issues - each task’s loss func-
tion often exhibits distinct scales and convergence behav-
iors, jointly minimizing them can lead to optimization con-
flicts and performance degradation. To address this is-
sue, prior work proposes to estimate loss weights dynam-
ically [13, 20, 25, 34, 36, 37, 52], mitigating conflicts be-
tween gradient conflicts [14, 16, 35, 57, 76] or aligning fea-
tures with single-task models [30, 31].

Our work is more related to the second one which aims
at designing architectures [3, 4, 6, 27, 33, 50, 56, 58, 64,
64, 79, 80] that better share information across tasks by
cross-task attention mechanisms [45], task-specific atten-
tion modules [2, 37], cross-tasks feature interaction [59,
71], gating strategies or mixture of experts modules [5, 15,
18, 21, 73], visual prompting [38, 72] and distillation of
multiple visual foundation models [23, 42, 48]. However,
these methods mainly capture cross-task relations within
the 2D space, and two recent works [32, 81] show that
3D-awareness is vital for learning more structured fea-
tures that are shared and beneficial for all tasks by using
NeRF as a decoder or a 3D-aware regularizer. However,
MuvieNeRF [81] requires multiple views and ground-truth
camera parameters, limiting the usages for practical scenar-
ios. While 3DMTL [32] does not require camera parame-
ters during inference and can be applied to standard MTL
settings with single-view input, it is shown that the method
has limited capacity of leveraging multi-view data for en-
hancing the 3D-awareness.

Unlike existing methods, we propose to enable MTL to
be 3D-aware by equipping the standard MTL encoder with a
cross-view module capturing cross-view relations, allowing
the model to learn representations that are simultaneously
task-aligned and geometry-aware. Additionally, our method
is architecture agnostic and can be applied to both single
and multi-view data without requiring camera parameters
during inference.

2.2. 3D Scene Reconstruction and Synthesis

Our approach is also related to methods that learn 3D
scene representations for multi-view scene reconstruction
and synthesis [7, 9, 12, 19, 29, 40, 44, 61, 62, 68, 78]. Ear-
lier works [26, 44] in this field represent only a single scene
per model, require many calibrated views, or are not able
to perform other tasks than novel view synthesis such as
semantic segmentation, depth estimation. Zhi et al. [82] ex-
tend the standard NeRF pipeline through a parallel semantic
segmentation branch to jointly encode semantic information
of the 3D scene, and obtain 2D segmentations by rendering
the scene for a given view. Panoptic Neural Fields [28] pre-
dict a radiance field encoding color, density, instance, and
category labels for any 3D point by combining multiple en-
coders for both background and individual object instances.
However, this approach is limited to predicting these tasks

on novel views of previously seen scenes. Consequently, it
cannot be applied to entirely new scenes without additional
training and is constrained to handling only rigid objects.

PixelNeRF [74] and PixelSplat

[10] condition a
NeRF [44] or Gaussian Splatting [26] on image inputs
through an encoder, allowing for the modeling of multiple
scenes jointly and generalizes to unseen scenes, however,
the work focuses only on synthesizing novel views. MVS-
plat [12] further improves PixelSplat [10] by efficiently in-
corporating cross-view correlations to improve the scene re-
construction. Building on this, DepthSplat [67] proposes to
leverage depth prediction from a single-view depth model
for further improving the quality of 3D scene reconstruc-
tion. More recently, Wang et al. [61] propose VGGT that
directly infers a set of 3D scene attributes from multiple
views using a single, efficient feed-forward transformer.

In contrast to these methods that focus on scene recon-
struction or synthesis, our work focuses on joint learning of
dense vision problems in novel scenes and leverages cross-
view correlation as a geometry cue to bring a beneficial
structure to the learned representations. Our method can
be trained from single-view or multi-view inputs and is not
limited to a fixed architecture or specific set of tasks.

3. Methodology

3.1. Multi-task Learning

In multi-task learning (MTL), we aim to train a single model
that takes an RGB image as input and simultaneously pre-
dicts multiple dense output targets, such as depth, edges,
semantic labels, and surface normals. Formally, with an in-
put image I ∈ RH×W ×3, the goal is to estimate a set of
task-specific outputs Y = {y1, . . . , yT } corresponding to
T different tasks.

A common approach to MTL is to employ a shared en-
coder with T task-specific decoders architecture, where a
feature extractor f (·) maps the input image to a latent rep-
resentation f (I) ∈ RH ′×W ′×C. This shared representation
is then processed by T lightweight task-specific decoders
{ht}T
t=1 to generate the task predictions ˆyt = ht ◦ f (I).
Such designs exploit the redundancy between related tasks
and improve training efficiency by sharing features across
tasks.

The model is typically trained on a single-view labeled
dataset D with N image-label pairs by jointly minimizing
multiple losses:

min
f,{ht}T

t=1

1
N

(cid:88)

(cid:88)

(I,Y)∈D

yt∈Y

ℓt(ht ◦ f (I)), yt),

(1)

where ℓt denotes the task-specific loss function, e.g., cross-
entropy for segmentation, L1 loss for depth estimation.

3

Figure 2. Illustration of our method for integrating cross-view correlation for enabling 3D-aware MTL. Given an image I1, we feed
it and its neighbour view I2 into the MTL encoder f (·) and extract the MTL features f (I1) and f (I2). In parallel, our lightweight cross-
view module (CvM) g(·) takes as input both views. In CvM, a spatial-aware encoder s(·) encodes geometric-biased features, followed by a
multi-view transformer m(·) that enables information exchanged across views and outputs cross-view features F1 and F2. A cost volume
module e(·) then converts F1 and F2 to the cost volume C1 and C2 by warping the feature from one view to another given their relative
camera parameters and matching features across views. Finally, both cost volume and cross-view feature are concatenated with the MTL
features, forming the geometric-aware MTL feature ˜F1 and ˜F2 for estimating predictions of multiple dense vision tasks.

3.2. MTL with Cross-view Correlations

While existing multi-task learning benefits from feature
sharing, it relies on single-view 2D images, and its inherent
lack of 3D awareness often results in geometric inconsisten-
cies between related tasks. To mitigate this, one straightfor-
ward approach is to include multi-view data (e.g., video se-
quences) for training multi-task learning (MTL) models to
improve geometric consistency. However, simply mapping
multi-view inputs to the desired task ground-truths does not
ensure consistency across views of the same scene, which
is a crucial geometric cue for scene understanding.

To address this, we propose a 3D-aware multi-task learn-
ing framework that augments the shared encoder f (·) with a
lightweight cross-view module (CvM) g(·)—shared across
all tasks—comprising: (i) a spatial-aware encoder that ex-
tracts geometry-biased features from paired views; (ii) a
multi-view transformer that performs self/cross-attention
to exchange information and produce cross-view enhanced
features; and (iii) a differentiable cost volume builder that
warps and matches features across depth hypotheses to ex-
plicitly encode cross-view correlations. The resulting geo-
metric representation is fused with features from f (·) to ob-
tain task-specific predictions (Fig. 2), enforcing cross-view
geometric consistency and improving 3D coherence across
tasks. Fig. 2 illustrates the overall pipeline of our method.
The detailed design of our CvM module is as follows:
Spatial-aware encoder provides geometry-biased fea-
tures from each view that decoupled from monocular MTL
cues, to serve as clean inputs for cross-view correlation
modeling shared by all tasks. More specifically, given an

image I1, we feed it and its neighboring views {Ii}V
i=2 into
the MTL encoder to extract the MTL features {f (Ii)}V
i=1.
In this work, we use 1 neighbour view, i.e., V = 2, but
the method supports more views. One could simply uti-
lize the MTL features for cross-view matching and regu-
larizing cross-view consistency. However, we argue that
this can lead to interference between monocular MTL and
cross-view matching, leading to higher difficulty in training
(shown in Tab. 5) and extending to other MTL models.

To this end, we instead design a cross-view module that
operates in parallel with the MTL encoder. This cross-view
module consists of a spatial-aware encoder s(·) that ex-
tracts geometric-aware features, followed by a multi-view
transformer m(·) which aggregates intra- and cross-view
correspondences, and a cost volume module e(·) for con-
structing cross-view correlations as geometric representa-
tions. The spatial-aware encoder s(·) is implemented as
a shallow ResNet-like [22] Convolutional Neural Network
(CNN), similar to [12, 66], to extract spatial-aware down-
sampled features of the all views {s(Ii)}V

i=1.

aggregates

Multi-view transformer
complementary
intra- and cross-view context
to strengthen correspon-
dences and disambiguate occlusions/textureless regions,
yielding cross-view enhanced features for subsequent
Instead of directly matching
geometry construction.
spatial-aware features {s(Ii)}V
i=1, we adopt a multi-
view transformer,
implemented as a multi-view Swin
Transformer [39, 65–67], consisting of stacked self- and
cross-attention layers to facilitate information exchange
across views. Within this transformer, for each view, we

4

Input ImagesSelf-view AttentionCross-view AttentionLayer ×MDepthDecoderSeg.DecoderNorm.Decoder⋯Multi-view FeaturesMTL FeatureMulti-view Transformer m( )Task KDecoderLossCost VolumeLossLossCross-view Module (CvM) g(  )DecodersCameraConcatConcat⋯Spatial-aware EncoderCost VolumeCost Volume Module  e( )matchingmatchingwarpingwarpingMTL Encodergeometric-awareMTL Featurecompute attention with respect to its neighboring views1,
enabling the transformer
to aggregate complementary
visual cues and disambiguate challenging regions such as
occlusions and textureless surfaces. To balance computa-
tional efficiency and geometric consistency, we follow a
local attention design similar to Swin Transformer [39],
where attention is restricted within spatial windows but
is repeated across all scales and views. This ensures
that the resulting features are both geometry-aware and
scalable to large input resolutions, which is important
for dense vision tasks. The output of the multi-view
transformer is a set of cross-view enhanced feature maps
{Fi}V
i=1 = m({s(Ii)}V
i=1), which are subsequently used
for constructing the cost volume.
Cost volume module
converts learned correspondences
into an explicit, differentiable 3D representation by building
a depth-parameterized cost volume that enforces geomet-
ric consistency. Given cross-view enhanced feature maps
{Fi}V
i=1, we aim to encode the feature matching informa-
tion across views as a geometric cue, shared across all dense
vision tasks, to improve their performance. Following prior
work in multi-view stereo [66, 70], we construct a differ-
entiable cost volume to explicitly model the geometric con-
sistency across views. To achieve this, we first define a set
of L candidate depth planes {d1, d2, . . . , dL} sampled uni-
formly in inverse depth space. For each candidate depth
d, the feature of one neighboring view Ij is warped to the
reference view Ii using their camera intrinsics and relative
pose, producing ˆF (d)
j→i.

For each view Ii, we then match its feature and each
neighbour view at each pixel location using the dot-product
similarity between the feature and the warped features for
each depth candidate and aggregate over all neighbour
views and all depth candidates:

Ci = e({Fi}V

i=1) =

1
V − 1

V
(cid:88)

L
(cid:88)

d=1

j=1
j̸=i

Fi · ˆF (d)
j→i
√
K

,

(2)

where K is the channel dimension for normalization. And
this yields a 3D cost volume Ci ∈ RH×W ×D for each view
shared across all tasks.
Training objective. Finally, we concatenate the cost vol-
ume Ci and the cross-view enhanced feature Fi with the
MTL feature f (Ii) to form the 3D-aware multi-task feature
˜FIi = concat (f (Ii) , Ci, Fi) for estimating multi-task pre-
dictions. We then measure the mismatch between ground-
truth labels and the predictions obtained from the spatial-

1Our method supports V > 2 though we use V = 2 by default. For
each reference view that has more than 2 neighbour views (i.e., V > 3),
we perform cross-attention between the reference view and its top-2 near-
est neighboring views, which are selected based on their camera distances
to the reference view to ensure better trade-off between performance and
computational efficiency.

aware MTL feature, and jointly optimize the model by min-
imizing all task losses as in Eq. (1):

min
f,{ht}T

t=1,g

1
N V

(cid:88)

(cid:88)

ℓt(ht ◦ ˜FIi, yt), (3)

{(Ii,Yi)}V

i=1∈D

yt∈Yi

where g = e ◦ m ◦ s is the cross-view module that consists
the spatial-aware encoder s, multi-view transformer m and
the cost volume module e.
Training and inference with single-view inputs. Al-
though our cross-view module requires at least two views
as input, during inference, often only a single-view image
is available. We address this by duplicating the single-view
image to serve as the neighboring view, enabling multi-task
predictions. We employ the same strategy for training our
method on single-view datasets and found that it still per-
forms effectively (as shown in Tab. 2 and Tab. 3). We
hypothesize that training the cross-view module on dupli-
cated single-view images can prevent it from capturing spu-
rious correlations between identical views, thereby enhanc-
ing its robustness. However, further improvements could be
achieved through augmentation or multi-view image gener-
ation techniques, and we leave this for future work.

4. Experiments

In this section, we first detail the benchmarks and our imple-
mentation, followed by a quantitative and qualitative analy-
sis of our method. Please refer to the supplementary mate-
rials for more results and details.

4.1. Datasets

NYUv2 [54]
is a popular MTL benchmark consisting of
1449 indoor RGB-D images captured with a Microsoft
Kinect sensor. We follow the standard split [17] and we
use 795 and 654 images for training and testing. Following
the prior work [42, 71], we perform four tasks, including
40-class semantic segmentation, depth estimation, surface
normal prediction, and boundary detection.
NYUv2 Video Frames. Following prior work [32], we
leverage raw RGB-D video sequences from the NYUv2
dataset [54], extracting additional video frames to construct
multi-view inputs. We also follow 3DMTL [32] and use
COLMAP [51] to estimate relative camera poses between
adjacent frames. These video frames only have depth anno-
tations and they are used for training in multi-view setting.
PASCAL-Context [11]
provides dense annotations for
various visual
including semantic segmentation,
boundary detection, and human part segmentation. We fol-
low [60] and also perform saliency detection, and surface
normal prediction with annotation from Vandenhende et
al. [60]. We adopt the standard splits [60, 71]: 4998 im-
ages for training and 5105 images for testing.

tasks,

5

Method

Seg.
(mIoU) ↑

Depth
(RMSE) ↓

Normal
(mErr) ↓

Boundary
(odsF) ↑

∆MTL ↑

SAK [42] w/o video
SAK [42]
Ours

DINOv3 [55] w/o video
DINOv3 [55]
3DMTL∗
Ours

63.18
62.60
62.78

63.68
64.03
64.25
65.27

0.4313
0.4093
0.4034

0.4113
0.3954
0.3952
0.3836

16.25
16.19
16.10

15.53
15.35
15.24
15.35

79.43
79.58
80.52

80.10
80.52
80.15
81.69

0.00
1.19
2.03

0.00
1.52
1.68
3.09

Table 1. Quantitative comparison of our method on NYUv2
dataset + extra video frames with multiple views. ∗: We reproduce
3DMTL [32] with Dinov3 backbone. ∆MTL is computed using
“SAK [42] w/o video” and “DINOv3 [55] w/o video” as baseline,
respectively.

4.2. Implementation Details

Our method is architecture agnostic and can be applied
to different state-of-the-art MTL methods. We apply our
method to the recent SAK [42], RADIO [48] from Lu et
al. [42] and DINOv3 [55], by attaching the cross-view
module (CvM) to their encoder. For all experiments, we
follow the identical training and evaluation protocol of
prior work [42]. We implement our model in PyTorch
[46] and use the same loss functions and loss weights as
in [42, 60, 71]. Across all experiments, we use ViT-L as the
backbone for MTL encoder. For CvM, our spatial-aware
encoder produces features with 128 dimensional at 1/8 in-
put resolution, followed by the multi-view transformer with
6 self and cross-view attention layers. The number of depth
candidates L is set to be 128 to uniformly sample depth can-
didates from 0.0001 to 10. Please refer to supplementary for
more details.
Evaluation Metrics. We follow the previous methods
[42, 71], measuring semantic segmentation and human pars-
ing by the mean Intersection over Union (mIoU), saliency
detection by maximum F-measure (maxF), surface normal
estimation by mean error (mErr) of angles, depth estimation
by Root Mean Square Error (RMSE), and boundary detec-
tion by optimal-dataset scale F-measure (odsF) [43, 47]. We
also report the multi-task learning performance ∆MTL, i.e.,
average performance gains across all tasks w.r.t. to a base-
line, e.g., single task learning method, as in prior work [60].

4.3. Results

MTL with Multiple Views. We perform experiments on
multi-view data by training models on both single-view
training images and video frames on NYUv2 and evaluating
models on the single-view testing set of NYUv2. We incor-
porate our method with SAK [42] and DINOv3 [55] in this
setting, and the results are depicted in Tab. 1. We observe
that for both SAK [42] and DINOv3 [55], simply intro-
ducing multi-view data for training improves MTL perfor-
mance, such as depth and surface normal estimation. How-

Method

STL
MTL

TaskExperts [73]
BFCI [77]
TSP [63]
MLoRE [69]
InvPT [71]
3DMTL [32]

RADIO [48]
Ours

SAK [42]
Ours

DINOv3 [55]
Ours

Seg.

Normal Boundary
(mIoU) ↑ (RMSE) ↓ (mErr) ↓ (odsF) ↑

Depth

54.19
52.42

55.35
55.51
55.39
55.96
53.56
54.87

59.32
60.26

63.18
63.12

63.68
64.98

0.5560
0.5413

0.5157
0.4930
0.4961
0.5076
0.5183
0.5006

0.4698
0.4619

0.4313
0.4044

0.4113
0.3909

19.22
19.29

18.54
18.47
18.44
18.33
19.04
18.55

17.46
17.34

16.25
16.22

15.53
15.27

78.09
76.50

78.40
78.22
77.50
78.43
78.10
78.30

79.41
80.36

79.43
80.56

80.10
81.58

∆MTL ↑

0.00
-0.76

3.33
4.46
4.07
4.26
1.64
3.74

8.95
10.20

14.05
15.63

16.33
18.66

Table 2. Quantitative comparison of our method to the SotA meth-
ods on NYUv2 dataset. ∆MTL is computed using single-task
learning “STL” as baseline.

ever, this does not fully exploit the cross-view correlations.
In contrast, by explicitly modeling spatial correspondence
and aggregating cross-view features, our CvM enables more
effective use of multi-view signals. Notably, DINOv3 with
CvM trained on multi-view data achieves +1.57 over DI-
NOv3 trained with multi-view data, and +3.09 over the DI-
NOv3 baseline trained with single-view data.

We further compare our approach with 3DMTL [32],
which injects 3D awareness into MTL through a neural ren-
dering regularization. Our CvM achieves consistently bet-
ter results, improving segmentation by +1.0, boundary de-
tection by +1.5, and reducing depth RMSE from 0.3952 to
0.3836, while achieving comparable performance on sur-
face normal. These results strongly indicate that the cross-
view correlations learned by our method effectively en-
hance 3D awareness and hence improve MTL framework.
Comparisons with SotAs. Our method is not
lim-
ited to training on multi-view input and can be ap-
plied in a single–view setting for comparison with cur-
rent state-of-the-art (SotA) MTL methods. We compare
our method with SotAs methods and report the results on
NYUv2 and Pascal in Tab. 2 and Tab. 3, respectively.

On NYUv2, integrating our method with state-of-the-
art MTL methods consistently improves their MTL perfor-
mance by average over 1.7. Notably, our approach leads
to comprehensive improvements on RADIO [48] and DI-
NOv3 [55] across all tasks, and surpasses SAK [42] in
three out of four tasks, with comparable segmentation re-
sult. Moreover, our CvM demonstrates clear benefits in
geometry-intensive tasks such as depth estimation. Across
three MTL methods, our method improves depth by 4.29%
on average (e.g., from 0.4113 (Dinov3) to 0.3909 (Ours))
and boosts boundary detection F-score by 1.2 on average
(e.g., Ours vs Dinov3: 81.58 vs 80.10). Our method with

6

Seg.

Normal Boundary
Sal
(mIoU) ↑ (mIoU) ↑ (maxF) ↑ (mErr) ↓ (odsF) ↑

PartSeg

∆MTL ↑

Method

Seg.
(mIoU) ↑

Depth
(RMSE) ↓

Normal
(mErr) ↓

Boundary
(odsF) ↑

∆MTL ↑

Method

STL
MTL

TaskExpert [73]
BFCI [77]
TSP [63]
MLoRE [69]
InvPT [71]
3DMTL [32]

RADIO [48]
Ours

SAK [42]
Ours

DINOv3 [55]
Ours

81.61
79.26

80.64
80.64
81.48
81.41
79.03
79.53

81.11
81.18

84.01
84.41

84.07
84.56

72.77
68.28

69.42
70.06
70.64
70.52
67.61
69.12

71.50
71.75

76.99
77.68

77.29
77.97

83.80
84.16

84.87
84.64
84.86
84.90
84.81
84.94

85.17
85.26

84.65
84.83

84.40
84.56

13.87
14.06

13.56
13.82
13.69
13.51
14.15
13.53

13.49
13.42

13.82
13.61

13.70
13.66

75.24
71.59

73.30
72.96
74.80
75.42
73.00
74.00

74.80
76.95

76.27
76.79

76.30
79.29

0.00
-2.97

-0.97
-1.32
-0.22
0.16
-2.81
-1.08

0.29
1.07

2.30
3.07

2.52
3.71

Table 3. Quantitative comparison of our method to the SotA
methods on PASCAL-Context dataset. ∆MTL is computed us-
ing single-task learning “STL” as baseline.

Dinov3 achieves a new SotA across all tasks on NYUv2.

On PASCAL-Context, our method also brings consistent
improvements over SotA MTL approaches. By integrating
CvM into RADIO [48], SAK [42], and DINOv3 [55], our
method yields gains across all tasks and boosts MTL per-
formance. The results show that this hybrid design is ben-
eficial: despite the absence of multi-view inputs, our CvM
still helps to prevent MTL encoder from capturing noisy and
spurious view correlations between identical views and fur-
ther improves the MTL performance.
Training Cost. Our CvM introduces approximately 5M
additional parameters, making it a lightweight compo-
nent relative to the overall size of typical MTL encoders,
e.g., MTL models like RADIO [48], SAK [42], and DI-
NOv3 [55] typically contain 300–350M parameters. Our
proposed CvM accounts for only 1.5% of the total parame-
ter count of MTL encoder.

4.4. Ablation study

Here we conduct an in-depth analysis of our method to val-
idate the effectiveness of our CvM. All experimental anal-
yses are performed on NYUv2 dataset. Video frames in
NYUv2 are used during training. Please refer to supple-
mentary for more detailed results of Tabs. 5 to 7
Cost Volume & Cross-view Features. We aim to ex-
amine the contributions of the cost volume Ci and the
cross-view enhanced features Fi in our method. We start
with our method without both Ci and Fi, resulting in a stan-
dard MTL baseline “Ours w/o CV & CF”. We then add only
the cost volume, i.e., “Ours w/o CF” to verify the effective-
ness of cost volume. Based on “Ours w/o CF”, we further
add the cross-view features, which is our full model “Ours”.
The results are shown in Tab. 4, where we can see that
the cost volume alone effectively supplements the MTL
encoder with cross-view geometric cues and improves the
MTL performance (∆MTL) by an average of over 1%.

7

Ours w/o CV & CF
Ours w/o CF
Ours

64.03
64.86
65.27

0.3954
0.3853
0.3836

15.35
15.33
15.35

80.52
81.18
81.69

17.57
18.65
19.05

Table 4. Ablation study on cross-view module. “Ours w/o CV
& CF” is the baseline without our cross-view module. “Ours w/o
CF” indicate our method that only uses cost volume. “Ours” is our
full model that uses cost volume and cross-view feature. ∆MTL
is computed using “STL” in Tab. 2 as baseline.

When combined with the cross-view enhanced features, our
model achieves a further boost in performance, indicating
that the two components are complementary. These findings
validate the effectiveness of our design and demonstrate that
injecting cross-view information into a standard MTL en-
coder is beneficial for learning geometry-aware representa-
tions that enhance performance across multiple tasks.
Extracting spatial-aware features
plays a crucial role
for subsequent cost volume construction and 3D-aware
MTL. Apart from our design, we also consider three other
methods and report results in Tab. 5: (1) “MTL encoder”
uses the feature from the MTL encoder as spatial-aware
feature.
(2) “MTL encoder + LoRA [24]” attaches low-
rank adapters (LoRA) [24] (rank and α is set to 16, scal-
ing factor s=1) into the MTL encoder to adapt the features
from MTL encoder as spatial-aware features. (3) “MTL en-
coder + Adapter [42]” appends adapters from SAK [42] to
the MTL encoder for encoding spatial-aware features. As
shown in Tab. 5, our design achieves the highest MTL per-
formance. We attribute this to the strong inductive bias of
CNNs in modeling spatial structures, resulting in higher-
quality spatial-aware features. Beyond performance advan-
tages, using a lightweight independent spatial-aware en-
coder instead of modifying the MTL encoder offers a non-
intrusive mechanism to supply 3D-aware features, making
our method architecture-agnostic and easily integrable with
various MTL backbones.
Number of Depth Candidates L can affect the recon-
struction of cost volume, and we experiment with 128, 256,
384, and 512 candidates while keeping the depth range fixed
to investigate the effect of L. As shown in Tab. 6, increas-
ing the number of candidates to 512 improves performance.
However, using 512 depth candidates inevitably increases
the computational cost significantly. For better trade-off be-
tween efficiency and performance, we use 128 depth candi-
dates. This also aligns with the choices in 3D reconstruction
pipelines such as MVSplat [12] and DepthSplat [67].
Number of Views. We use one neighbour view (V=2)
while our method supports more views. We performed
experiments with V = 2, 3, 4 and results are reported in
Tab. 7. We can see that increasing the number of views can
help learning better geometric shapes and improve perfor-
mance, while using V = 2 is sufficient and efficient.

Spatial-aware
Encoder

MTL
Encoder

MTL Encoder
+ LoRA [24]

MTL Encoder
+ Adapter [42]

Ours

Number of
Depth

96

128

256

384

512

Number of
Views

4

3

2

∆MTL ↑

18.84

18.87

18.98

19.05

∆MTL ↑

18.88 19.05 18.62 18.46 19.25

∆MTL ↑

18.63 19.20 19.05

Table 5. Comparisons of various spatial-aware features
methods in cross-view module on NYUv2. ∆MTL is
computed using “STL” in Tab. 2 as baseline.

Table 6. Comparisons of various number
of depth candidates on NYUv2. ∆MTL is
computed using “STL” in Tab. 2 as baseline.

Table 7. Results of various num-
ber of views. ∆MTL is com-
puted w.r.t. “STL” in Tab. 2.

Figure 3. Qualitative Comparisons on NYUv2. The first column shows the RGB image, and the remaining columns display either the
ground-truth or model predictions. The last row shows the ground-truth of four tasks. The first to the fourth row shows the predictions of
SAK, Dinov3, Dinov3 trained with videos as multi-view data, and our method, respectively.

4.5. Qualitative Results

We visualize task predictions for four methods: SAK [42],
DINOv3 [55], DINOv3 trained with multi-view video data,
and Ours. As shown in Fig. 3, SAK and single-view DI-
NOv3 mis-segment the bookshelf and table-leg areas and
produce blurred depth and noisy normals. DINOv3 trained
with multi-view data improves the prediction but it still fails
to recover fine geometry and boundaries. Our method can
be observed to estimate more accurate predictions, yield-
ing accurate segmentation of thin structures, sharper depth
discontinuities, more stable normals, and clearer bound-
aries. These results strongly verify that geometric informa-

tion is crucial for comprehensive scene understanding, and
our method is capable of injecting geometric consistency
into MTL methods.

5. Conclusion and Future Work

In this paper, we demonstrate that cross-view consistency
provides crucial geometric cues for multi-task dense pre-
diction in scene understanding across several benchmarks.
We introduce a Cross-view Module (CvM) for MTL that es-
timates cross-view correlations through a spatial-aware en-
coder with a multi-view transformer and cost-volume con-
struction. Through extensive experiments, we have demon-

8

Ground-truthOursDINOv3+VideoDINOv3SAKImageSegmentationDepthNormalBoundarystrated that CvM can seamlessly integrate into existing
multi-task learning architectures and supports both single-
and multi-view input. Despite its effectiveness, our method
has limitations: it is designed for static scenes, whereas dy-
namic environments with moving objects or camera motion
introduce additional challenges. Future work will explore
more efficient multi-view modeling and motion-aware ex-
tensions to better handle dynamic scenes.

Acknowledgement

We thank Dima Damen, Xiang Li, Yuedong Chen and
Haofei Xu for their valuable feedback and comments. This
work was supported in part by access to the Isambard-AI
system through the UKRI Gateway Scheme.

References

[1] Stefan Ainetter, Christoph B¨ohm, Rohit Dhakate, Stephan
Weiss, and Friedrich Fraundorfer. Depth-aware object seg-
mentation and grasp detection for robotic picking tasks.
arXiv preprint arXiv:2111.11114, 2021. 1

[2] Deblina Bhattacharjee, Sabine S¨usstrunk, and Mathieu Salz-
mann. Vision transformer adapters for generalizable multi-
task learning. arXiv preprint arXiv:2308.12372, 2023. 3
[3] Hakan Bilen and Andrea Vedaldi. Integrated perception with
recurrent multi-task neural networks. In NeuIPS, pages 235–
243, 2016. 3

[4] Felix JS Bragman, Ryutaro Tanno, Sebastien Ourselin,
Daniel C Alexander, and Jorge Cardoso. Stochastic filter
groups for multi-task cnns: Learning specialist and general-
ist convolution kernels. In ICCV, pages 1385–1394, 2019.
3

[5] David Bruggemann, Menelaos Kanakis, Stamatios Geor-
goulis, and Luc Van Gool. Automated search for resource-
arXiv preprint
efficient branched multi-task networks.
arXiv:2008.10292, 2020. 3

[6] David Bruggemann, Menelaos Kanakis, Anton Obukhov,
Stamatios Georgoulis, and Luc Van Gool. Exploring re-
In ICCV,
lational context for multi-task dense prediction.
2021. 3

[7] Shengqu Cai, Anton Obukhov, Dengxin Dai, and Luc
Van Gool. Pix2nerf: Unsupervised conditional p-gan for
single image to neural radiance fields translation. In CVPR,
pages 3981–3990, 2022. 3

[8] Rich Caruana. Multitask learning. Machine learning, 28(1):

41–75, 1997. 1, 2

[9] Eric R Chan, Marco Monteiro, Petr Kellnhofer, Jiajun Wu,
and Gordon Wetzstein. pi-gan: Periodic implicit genera-
tive adversarial networks for 3d-aware image synthesis. In
CVPR, pages 5799–5809, 2021. 3

[10] David Charatan, Sizhe Lester Li, Andrea Tagliasacchi, and
Vincent Sitzmann. pixelsplat: 3d gaussian splats from image
pairs for scalable generalizable 3d reconstruction. In CVPR,
pages 19457–19467, 2024. 3

[11] Xianjie Chen, Roozbeh Mottaghi, Xiaobai Liu, Sanja Fidler,
Raquel Urtasun, and Alan Yuille. Detect what you can: De-

tecting and representing objects using holistic models and
body parts. In CVPR, pages 1971–1978, 2014. 5

[12] Yuedong Chen, Haofei Xu, Chuanxia Zheng, Bohan Zhuang,
Marc Pollefeys, Andreas Geiger, Tat-Jen Cham, and Jianfei
Cai. Mvsplat: Efficient 3d gaussian splatting from sparse
In ECCV, pages 370–386. Springer,
multi-view images.
2024. 2, 3, 4, 7, 13

[13] Zhao Chen, Vijay Badrinarayanan, Chen-Yu Lee, and An-
drew Rabinovich. Gradnorm: Gradient normalization for
adaptive loss balancing in deep multitask networks. In ICML,
pages 794–803. PMLR, 2018. 3

[14] Zhao Chen, Jiquan Ngiam, Yanping Huang, Thang Luong,
Henrik Kretzschmar, Yuning Chai, and Dragomir Anguelov.
Just pick a sign: Optimizing deep multitask models with gra-
dient sign dropout. NeurIPS, 2020. 3

[15] Zitian Chen, Yikang Shen, Mingyu Ding, Zhenfang Chen,
Hengshuang Zhao, Erik G Learned-Miller, and Chuang
Gan. Mod-squad: Designing mixtures of experts as modular
multi-task learners. In CVPR, pages 11828–11837, 2023. 2,
3

[16] Sumanth Chennupati, Ganesh Sistu, Senthil Yogamani, and
Samir A Rawashdeh. Multinet++: Multi-stream feature ag-
gregation and geometric loss strategy for multi-task learning.
In CVPR Workshop, 2019. 3

[17] David Eigen and Rob Fergus. Predicting depth, surface nor-
mals and semantic labels with a common multi-scale convo-
lutional architecture. In ICCV, pages 2650–2658, 2015. 5

[18] Zhiwen Fan, Rishov Sarkar, Ziyu Jiang, Tianlong Chen, Kai
Zou, Yu Cheng, Cong Hao, Zhangyang Wang, et al. M3vit:
Mixture-of-experts vision transformer for efficient multi-
task learning with model-accelerator co-design. NeurIPS,
35:28441–28457, 2022. 2, 3

[19] Jiatao Gu, Lingjie Liu, Peng Wang,

and Christian
Stylenerf: A style-based 3d-aware genera-
arXiv preprint

Theobalt.
tor for high-resolution image synthesis.
arXiv:2110.08985, 2021. 3

[20] Michelle Guo, Albert Haque, De-An Huang, Serena Yeung,
and Li Fei-Fei. Dynamic task prioritization for multitask
learning. In ECCV, pages 270–287, 2018. 3

[21] Pengsheng Guo, Chen-Yu Lee, and Daniel Ulbricht. Learn-
ing to branch for multi-task learning. In ICML, pages 3854–
3863. PMLR, 2020. 3

[22] Kaiming He, Xiangyu Zhang, Shaoqing Ren, and Jian Sun.
In CVPR,

Deep residual learning for image recognition.
pages 770–778, 2016. 4, 12

[23] Greg Heinrich, Mike Ranzinger, Hongxu Yin, Yao Lu, Jan
Kautz, Andrew Tao, Bryan Catanzaro, and Pavlo Molchanov.
Improved baselines for agglomerative vision
Radiov2. 5:
In CVPR, pages 22487–22497, 2025.
foundation models.
2, 3

[24] Edward J Hu, Yelong Shen, Phillip Wallis, Zeyuan Allen-
Zhu, Yuanzhi Li, Shean Wang, Lu Wang, Weizhu Chen, et al.
Lora: Low-rank adaptation of large language models. ICLR,
1(2):3, 2022. 7, 8, 12

[25] Alex Kendall, Yarin Gal, and Roberto Cipolla. Multi-task
learning using uncertainty to weigh losses for scene geome-
try and semantics. In CVPR, pages 7482–7491, 2018. 3

9

[26] Bernhard Kerbl, Georgios Kopanas, Thomas Leimk¨uhler,
and George Drettakis. 3d gaussian splatting for real-time
radiance field rendering. ACM Trans. Graph., 42(4):139–1,
2023. 3

[27] Iasonas Kokkinos. Ubernet: Training a universal convolu-
tional neural network for low-, mid-, and high-level vision
using diverse datasets and limited memory. In CVPR, pages
6129–6138, 2017. 3

[28] Abhijit Kundu, Kyle Genova, Xiaoqi Yin, Alireza Fathi, Car-
oline Pantofaru, Leonidas J Guibas, Andrea Tagliasacchi,
Frank Dellaert, and Thomas Funkhouser. Panoptic neural
fields: A semantic object-aware neural scene representation.
In CVPR, pages 12871–12881, 2022. 3

[29] Vincent Leroy, Yohann Cabon, and J´erˆome Revaud. Ground-
ing image matching in 3d with mast3r. In ECCV, pages 71–
91. Springer, 2024. 3

[30] Wei-Hong Li and Hakan Bilen. Knowledge distillation for
multi-task learning. In ECCV Workshop on Imbalance Prob-
lems in Computer Vision, pages 163–176. Springer, 2020. 3
[31] Wei-Hong Li, Xialei Liu, and Hakan Bilen. Universal repre-
sentations: A unified look at multiple task and domain learn-
ing. arXiv preprint arXiv:2204.02744, 2022. 3

[32] Wei-Hong Li, Steven McDonagh, Ales Leonardis, and
Hakan Bilen. Multi-task learning with 3d-aware regulariza-
tion. In ICLR, 2024. 1, 2, 3, 5, 6, 7, 13, 14

[33] Jason Liang, Elliot Meyerson, and Risto Miikkulainen. Evo-
lutionary architecture search for deep multitask networks. In
Proceedings of the Genetic and Evolutionary Computation
Conference, pages 466–473, 2018. 3

[34] Xi Lin, Hui-Ling Zhen, Zhenhua Li, Qing-Fu Zhang, and
Sam Kwong. Pareto multi-task learning. NeurIPS, 32:
12060–12070, 2019. 3

[35] Bo Liu, Xingchao Liu, Xiaojie Jin, Peter Stone, and Qiang
Liu. Conflict-averse gradient descent for multi-task learning.
NeurIPS, 2021. 3

[36] Liyang Liu, Yi Li, Zhanghui Kuang, Jing-Hao Xue, Yimin
Chen, Wenming Yang, Qingmin Liao, and Wayne Zhang.
Towards impartial multi-task learning. In ICLR, 2021. 3
[37] Shikun Liu, Edward Johns, and Andrew J Davison. End-
In CVPR, pages

to-end multi-task learning with attention.
1871–1880, 2019. 1, 3

[38] Yajing Liu, Yuning Lu, Hao Liu, Yaozu An, Zhuoran Xu,
Zhuokun Yao, Baofeng Zhang, Zhiwei Xiong, and Chen-
guang Gui. Hierarchical prompt learning for multi-task
learning. In CVPR, pages 10888–10898, 2023. 3

[39] Ze Liu, Yutong Lin, Yue Cao, Han Hu, Yixuan Wei, Zheng
Zhang, Stephen Lin, and Baining Guo. Swin transformer:
Hierarchical vision transformer using shifted windows.
In
CVPR, pages 10012–10022, 2021. 4, 5, 12

[40] Stephen Lombardi, Tomas Simon, Jason Saragih, Gabriel
Schwartz, Andreas Lehrmann, and Yaser Sheikh. Neural vol-
umes: Learning dynamic renderable volumes from images.
ACM Trans. Graph., 2019. 3

[41] Ilya Loshchilov and Frank Hutter. Decoupled weight decay

regularization. arXiv preprint arXiv:1711.05101, 2017. 12

[42] Yuxiang Lu, Shengcao Cao, and Yu-Xiong Wang. Swiss
army knife: Synergizing biases in knowledge from vision

foundation models for multi-task learning. In ICLR, 2025.
2, 3, 5, 6, 7, 8, 12, 14, 16

[43] David R Martin, Charless C Fowlkes, and Jitendra Ma-
lik. Learning to detect natural image boundaries using local
brightness, color, and texture cues. TPAMI, 26(5):530–549,
2004. 6

[44] Ben Mildenhall, Pratul P Srinivasan, Matthew Tancik,
Jonathan T Barron, Ravi Ramamoorthi, and Ren Ng. Nerf:
Representing scenes as neural radiance fields for view syn-
thesis. In ECCV, 2020. 2, 3

[45] Ishan Misra, Abhinav Shrivastava, Abhinav Gupta, and Mar-
tial Hebert. Cross-stitch networks for multi-task learning. In
CVPR, pages 3994–4003, 2016. 3

[46] Adam Paszke, Sam Gross, Francisco Massa, Adam Lerer,
James Bradbury, Gregory Chanan, Trevor Killeen, Zem-
ing Lin, Natalia Gimelshein, Luca Antiga, et al. Pytorch:
An imperative style, high-performance deep learning library.
NeuIPS, 32, 2019. 6, 12

[47] Jordi Pont-Tuset and Ferran Marques. Supervised evalua-
tion of image segmentation and object proposal techniques.
TPAMI, 38(7):1465–1478, 2015. 6

[48] Mike Ranzinger, Greg Heinrich, Jan Kautz, and Pavlo
Molchanov. Am-radio: Agglomerative vision foundation
model reduce all domains into one. In CVPR, pages 12490–
12500, 2024. 2, 3, 6, 7, 12, 13, 14

[49] Sebastian Ruder. An overview of multi-task learning in deep
neural networks. arXiv preprint arXiv:1706.05098, 2017. 2
[50] Sebastian Ruder, Joachim Bingel, Isabelle Augenstein, and
Anders Søgaard. Latent multi-task architecture learning. In
AAAI, pages 4822–4829, 2019. 3

[51] Johannes Lutz Sch¨onberger and Jan-Michael Frahm.
Structure-from-motion revisited. In CVPR, 2016. 5, 13
[52] Ozan Sener and Vladlen Koltun. Multi-task learning as

multi-objective optimization. NeurIPS, 2018. 3

[53] Noam Shazeer. Glu variants improve transformer. arXiv

preprint arXiv:2002.05202, 2020. 12

[54] Nathan Silberman, Derek Hoiem, Pushmeet Kohli, and Rob
Fergus.
Indoor segmentation and support inference from
rgbd images. In ECCV, pages 746–760. Springer, 2012. 5,
13

[55] Oriane Sim´eoni, Huy V Vo, Maximilian Seitzer, Federico
Baldassarre, Maxime Oquab, Cijo Jose, Vasil Khalidov,
Marc Szafraniec, Seungeun Yi, Micha¨el Ramamonjisoa,
et al. Dinov3. arXiv preprint arXiv:2508.10104, 2025. 1,
6, 7, 8, 12, 13, 14, 16

[56] Gjorgji Strezoski, Nanne van Noord, and Marcel Worring.
Many task learning with task routing. In ICCV, pages 1375–
1384, 2019. 3

[57] Mihai Suteu and Yike Guo.

Regularizing deep multi-
task networks using orthogonal gradients. arXiv preprint
arXiv:1912.06844, 2019. 3

[58] Simon Vandenhende, Stamatios Georgoulis, Bert De Bra-
bandere, and Luc Van Gool. Branched multi-task networks:
deciding what layers to share. In BMVC, 2020. 3
[59] Simon Vandenhende, Stamatios Georgoulis,

and Luc
Van Gool. Mti-net: Multi-scale task interaction networks
for multi-task learning. In ECCV, pages 527–543. Springer,
2020. 3

10

deep, and pretrained foundation model eras. arXiv preprint
arXiv:2404.18961, 2024. 1

[76] Tianhe Yu, Saurabh Kumar, Abhishek Gupta, Sergey Levine,
Karol Hausman, and Chelsea Finn. Gradient surgery for
multi-task learning. NeurIPS, 2020. 3

[77] Jingdong Zhang,

Jiayuan Fan, Peng Ye, Bo Zhang,
Hancheng Ye, Baopu Li, Yancheng Cai, and Tao Chen. Re-
thinking of feature interaction for multi-task learning on
dense prediction. arXiv preprint arXiv:2312.13514, 2023.
6, 7, 14

[78] Shangzhan Zhang, Jianyuan Wang, Yinghao Xu, Nan Xue,
Christian Rupprecht, Xiaowei Zhou, Yujun Shen, and Gor-
don Wetzstein. Flare: Feed-forward geometry, appearance
and camera estimation from uncalibrated sparse views.
In
CVPR, pages 21936–21947, 2025. 3

[79] Zhenyu Zhang, Zhen Cui, Chunyan Xu, Zequn Jie, Xiang
Li, and Jian Yang. Joint task-recursive learning for semantic
In ECCV, pages 235–
segmentation and depth estimation.
251, 2018. 3

[80] Zhenyu Zhang, Zhen Cui, Chunyan Xu, Yan Yan, Nicu Sebe,
and Jian Yang. Pattern-affinitive propagation across depth,
surface normal and semantic segmentation. In CVPR, pages
4106–4115, 2019. 3

[81] Shuhong Zheng, Zhipeng Bao, Martial Hebert, and Yu-
Xiong Wang. Multi-task view synthesis with neural radiance
fields. In ICCV, pages 21538–21549, 2023. 2, 3

[82] Shuaifeng Zhi, Tristan Laidlow, Stefan Leutenegger, and An-
drew J Davison. In-place scene labelling and understanding
with implicit scene representation. In ICCV, pages 15838–
15847, 2021. 3

[60] Simon Vandenhende,

Stamatios Georgoulis, Wouter
Van Gansbeke, Marc Proesmans, Dengxin Dai, and Luc
Van Gool. Multi-task learning for dense prediction tasks: A
survey. TPAMI, 2021. 1, 2, 5, 6, 12

[61] Jianyuan Wang, Minghao Chen, Nikita Karaev, Andrea
Vedaldi, Christian Rupprecht, and David Novotny. Vggt: Vi-
sual geometry grounded transformer. In CVPR, pages 5294–
5306, 2025. 2, 3

[62] Shuzhe Wang, Vincent Leroy, Yohann Cabon, Boris
Chidlovskii, and Jerome Revaud. Dust3r: Geometric 3d vi-
sion made easy. In CVPR, pages 20697–20709, 2024. 3
[63] Shuo Wang, Jing Li, Zibo Zhao, Dongze Lian, Binbin
Huang, Xiaomei Wang, Zhengxin Li, and Shenghua Gao.
Tsp-transformer: Task-specific prompts boosted transformer
for holistic scene understanding. In WACV, pages 925–934,
2024. 2, 6, 7, 14

[64] Dan Xu, Wanli Ouyang, Xiaogang Wang, and Nicu Sebe.
Pad-net: Multi-tasks guided prediction-and-distillation net-
work for simultaneous depth estimation and scene parsing.
In CVPR, pages 675–684, 2018. 3

[65] Haofei Xu, Jing Zhang, Jianfei Cai, Hamid Rezatofighi, and
Dacheng Tao. Gmflow: Learning optical flow via global
matching. In CVPR, pages 8121–8130, 2022. 4

[66] Haofei Xu, Jing Zhang, Jianfei Cai, Hamid Rezatofighi,
Fisher Yu, Dacheng Tao, and Andreas Geiger. Unifying flow,
stereo and depth estimation. TPAMI, 45(11):13941–13958,
2023. 4, 5

[67] Haofei Xu, Songyou Peng, Fangjinhua Wang, Hermann
Blum, Daniel Barath, Andreas Geiger, and Marc Pollefeys.
Depthsplat: Connecting gaussian splatting and depth.
In
CVPR, pages 16453–16463, 2025. 2, 3, 4, 7, 13

[68] Jianing Yang, Alexander Sax, Kevin J Liang, Mikael Henaff,
Hao Tang, Ang Cao, Joyce Chai, Franziska Meier, and Matt
Feiszli. Fast3r: Towards 3d reconstruction of 1000+ images
in one forward pass. In CVPR, pages 21924–21935, 2025. 3
[69] Yuqi Yang, Peng-Tao Jiang, Qibin Hou, Hao Zhang, Jinwei
Chen, and Bo Li. Multi-task dense prediction via mixture of
low-rank experts. In CVPR, pages 27927–27937, 2024. 2, 6,
7, 14

[70] Yao Yao, Zixin Luo, Shiwei Li, Tian Fang, and Long Quan.
Mvsnet: Depth inference for unstructured multi-view stereo.
In ECCV, pages 767–783, 2018. 5

[71] Hanrong Ye and Dan Xu. Inverted pyramid multi-task trans-
former for dense scene understanding. In ECCV, pages 514–
530. Springer, 2022. 2, 3, 5, 6, 7, 12, 14

[72] Hanrong Ye and Dan Xu. Taskprompter: Spatial-channel
In
multi-task prompting for dense scene understanding.
ICLR, 2023. 2, 3

[73] Hanrong Ye and Dan Xu. Taskexpert: Dynamically assem-
bling multi-task representations with memorial mixture-of-
experts. In ICCV, pages 21828–21837, 2023. 2, 3, 6, 7, 14

[74] Alex Yu, Vickie Ye, Matthew Tancik, and Angjoo Kanazawa.
pixelnerf: Neural radiance fields from one or few images. In
CVPR, pages 4578–4587, 2021. 3

[75] Jun Yu, Yutong Dai, Xiaokang Liu, Jin Huang, Yishan
Shen, Ke Zhang, Rong Zhou, Eashan Adhikarla, Wenx-
uan Ye, Yixin Liu, et al. Unleashing the power of multi-
task learning: A comprehensive survey spanning traditional,

11

A1. More Details

A1.1. Implementation Details

We apply our method to different state-of-the-art MTL
including SAK [42], Radio [48] from Lu et
methods,
al. [42] and DINOv3 [55], by attaching the cross-view mod-
ule (CvM) to their encoder. For all experiments, we follow
identical training and evaluation protocal of prior work [42].
We implement our model in PyTorch [46] and use AdamW
[41] as optimizer with a learning rate of 2 × 10−5 and a
weight decay rate of 1 × 10−6. Polynomial learning rate
scheduler is used to dynamically adjust the learning rate.
We use a batch size of 4 and train each model for 40000
steps. The image size is 448×576 for NYUv2 and 512×512
for PASCAL-Context. We use the same loss functions and
loss weights as in Lu et al. [42, 60, 71]: cross-entroy loss for
segmentation, human parsing, saliency and boundary detec-
tion, L1 loss for depth and normal estimation. Across all
experiments, we use ViT-L as backbone for MTL encoder,
and utilize multi-scale features for vision transformer, i.e.,
intermediate features from layer 5, 12, 18, 24. More details
about the design of CvM is presented in Sec. A1.2.

A1.2. Details for CvM

In our CvM, we implement a ResNet-style [22] convo-
lutional network as the spatial-aware encoder to extract
geometry-sensitive features from multi-view RGB inputs.
The encoder consists of three residual blocks, progressively
reducing spatial resolution while increasing channel dimen-
sions, ultimately producing a 128-dimensional feature map
at 1/8 the input resolution. The spatial features are then fed
into the multi-view transformer module.

The multi-view transformer comprises six layers of self-
attention and cross-view attention, each employing the
Swin Transformer’s [39] window-based attention mech-
anism to preserve local context while enabling efficient
cross-view communication. To better align the cross-view
enhanced features with the MTL feature space, we re-
move the output normalization of the final cross-attention
layer and instead append a lightweight SwiGLU-based [53]
adapter module, which consists of a gated MLP layer. The
resulting cross-view enhanced features are subsequently
aligned using the camera intrinsics and relative poses be-
tween views to construct a cost volume. Specifically, given
a set of depth candidates d1, . . . , dL sampled in inverse-
depth space over a range of 0.0001 to 10 meters, we follow
a differentiable feature warping strategy to reproject the fea-
tures from neighboring views onto the coordinate frame of
the reference view. Concretely, for each pixel location in the
neighboring view, we back-project it into a 3D point at each
hypothesized depth using the its camera intrinsics. These
3D points are then transformed into the coordinate system
of the reference view using the relative camera pose. The

transformed 3D points are subsequently reprojected into the
reference image plane using its intrinsics, yielding a dense
sampling grid across depth planes. The resulting warped
features are used to construct a volumetric cost volume,
which encodes the view-wise matching information across
different depth planes and serves as a strong 3D-aware cue
for subsequent MTL prediction.

Then, both the cross-view enhanced features and cost
volume are then upsampled by a learned 4× upsampling
module. These upsampled features are concatenated with
the multi-scale features from the MTL encoder and fused
within the task-specific decoder heads. Finally, a linear
layer takes the fused 3D-aware multi-task feature as input
and regresses the MTL predictions for each task.

A2. Additional Results

A2.1. Detailed Results for Ablation Study

The detailed task-specific results for our ablation study on
extracting spatial-aware features (Tab. 5 in the main pa-
per), number of Depth Candidates L (Tab. 6 in the main
paper) and number of views (Tab. 7 in the main paper) are
presented in the following Tab. A8, Tab. A9 and Tab. A10,
respectively.

Spatial-aware
Encoder

Seg.
(mIoU) ↑

Depth
(RMSE) ↓

Normal
(mErr) ↓

Boundary
(odsF) ↑

∆MTL ↑

MTL Encoder
MTL Encoder
+ LoRA [24]
MTL Encoder
+ Adapter [42]
Ours

65.34

64.83

65.34

65.27

0.3847

0.3760

0.3814

0.3836

15.52

15.40

15.30

15.35

80.54

80.89

80.85

81.69

18.84

18.87

18.98

19.05

Table A8. Detailed MTL performance for comparisons of various
spatial-aware features methods in cross-view module on NYUv2.
∆MTL is computed using single-task learning “STL” in Tab. 2 in
the main paper as baseline.

Detailed Results for Ablation on Extracting Spatial-
aware Features. As shown in Tab. A8, although different
designs for extracting spatial-aware features exhibit varying
performance across tasks, our CNN-based design achieves
the highest overall MTL performance. This architecture-
agnostic and non-intrusive design also makes CvM readily
applicable to a wider range of MTL encoders, highlighting
its practical flexibility and generalizability.
Detailed Results for Ablation on Number of Depth Can-
didates.
In Tab. A9, increasing the number of depth can-
didates to 512 significantly improves depth estimation per-
formance, reducing the RMSE from 0.3836 (with 128 can-
didates) to 0.3778, while maintaining comparable perfor-
mance on the other tasks. However, such a fine-grained dis-
cretization of the depth range introduces substantial compu-
tational overhead due to the increased cost of feature warp-

12

#Depth
Candidates

Seg.
(mIoU) ↑

Depth
(RMSE) ↓

Normal
(mErr) ↓

Boundary
(odsF) ↑

∆MTL ↑

96
128
256
384
512

64.84
65.27
64.21
64.08
65.28

0.3827
0.3836
0.3832
0.3835
0.3778

15.32
15.35
15.29
15.34
15.37

81.54
81.69
81.58
81.51
81.57

18.88
19.05
18.62
18.46
19.25

Table A9. Detailed MTL performance for comparisons of various
number of depth candidates on NYUv2. ∆MTL is computed using
single-task learning “STL” in Tab. 2 in the main paper as baseline.

ing during cost volume construction. Considering the trade-
off between performance and efficiency, setting L = 128
offers an optimal balance, which aligns with commonly
adopted settings in recent 3D reconstruction pipelines such
as MVSplat [12] and DepthSplat [67].

Detailed Results for Ablation on Number of Views.
In
Tab. A10, we observe that increasing the number of input
views from 2 to 3 leads to improved overall MTL perfor-
mance. However, further increasing the number of views
to 4 results in a slight performance drop. We attribute this
to the increased complexity of learning cross-view correla-
tions from multiple views, which, when combined with the
inherent challenge of balancing multiple tasks in MTL, may
hinder effective optimization. Moreover, as NYUv2 video
sequences lack ground-truth camera poses, we rely on poses
estimated via COLMAP [51], which may introduce noise.
Using more views could amplify such pose estimation er-
rors, negatively impacting the quality of learned geometric
features. Future work may explore pose-free alternatives
or incorporate view-relative pose prediction to enable more
robust multi-view training.

Input
Views

Seg.
(mIoU) ↑

Depth
(RMSE) ↓

Normal
(mErr) ↓

Boundary
(odsF) ↑

∆MTL ↑

2
3
4

65.27
65.17
64.97

0.3836
0.3827
0.3913

15.35
15.24
15.28

81.69
81.72
81.61

19.05
19.20
18.63

Table A10. Detailed MTL performance for results of various
number of views. ∆MTL is computed using single-task learning
“STL” in Tab. 2 in the main paper as baseline.

A2.2. Depth Range for Pascal Dataset

Unlike the NYUv2 [54] dataset, which provides depth la-
bels and has a well-defined depth range of 0–10 meters,
the PASCAL-Context dataset does not include ground-
truth depth. As a result, the appropriate depth range for
constructing the cost volume remains uncertain. Given
that PASCAL-Context contains a diverse set of indoor
and outdoor scenes, we explore different candidate depth
ranges while keeping the number of candidates fixed at
L = 128.
Specifically, we evaluate three configu-
(0.0001, 10.0) (following the NYUv2 setting),
rations:

(0.0001, 50.0), and (0.0001, 100.0). The results are re-
ported in Tab. A11. Among all settings, reusing the
NYUv2 configuration (0.0001, 10.0) yields slightly better
MTL performance. However, the differences across the
three depth range configurations are marginal, indicating
that our method is not particularly sensitive to the choice
of depth range on the PASCAL-Context dataset. Therefore,
we adopt the NYUv2 configuration (0.0001, 10.0) for con-
sistency with the experiments conducted on NYUv2.

Depth Range

Seg.
(mIoU) ↑

PartSeg
(mIoU) ↑

Sal
(maxF) ↑

Normal
(mErr) ↓

Boundary
(odsF) ↑

∆MTL ↑

DINOv3 baseline
(0.0001, 10.0) (Ours)
(0.0001, 50.0)
(0.0001, 100.0)

84.07
84.56
84.58
84.50

77.29
77.97
77.89
77.86

84.40
84.56
84.52
84.50

13.70
13.66
13.67
13.66

76.30
79.29
79.28
79.32

2.52
3.71
3.67
3.66

Table A11. Ablation on depth range for constructing depth candi-
dates on PASCAL-Context. ∆MTL is computed using single-task
learning “STL” in Tab. 3 in the main paper as baseline.

A2.3. Results with ViT-B Backbones

In this section, we provide results with ViT-B backbones
to evaluate the generality of our method across different
backbone capacities and to complement the main results re-
ported with ViT-L.
MTL with Multiple Views. We first conduct multi-view
MTL experiments following the setup of Tab. 1 in the main
paper. Results are presented in Tab. A12. After reducing
the number of parameters in the MTL encoder, it becomes
increasingly difficult for the model to directly learn effec-
tive cross-view correlations and 3D awareness by simply
introducing multi-view data during training. Although this
strategy still improves overall MTL performance, it proves
inefficient for injecting 3D priors and shows limited benefits
across individual tasks.

In contrast, our CvM makes more effective use of the
multi-view data, enabling efficient injection of 3D aware-
ness into the MTL model. Specifically, our CvM leads to
an MTL performance gain of +2.31 and +3.19 for SAK and
DINOv3, respectively, compared to their baselines trained
without video data. Notably, when applied to DINOv3,
our method not only surpasses its multi-view trained coun-
terpart but also outperforms 3DMTL [32] across all tasks.
These results further confirm that CvM learns cross-view
correlations more effectively and consistently enhances the
performance of MTL models by introducing 3D geometric
awareness.
Comparison with SotAs. When integrating our CvM into
state-of-the-art MTL frameworks with ViT-B backbones,
following the same setting of Tab. 2 and Tab. 3 in the
main paper, we observe a similar trend of performance
improvement as with ViT-L. On the NYUv2 dataset, our
method consistently enhances the performance of both RA-
It also sur-
DIO [48] and DINOv3 [55] across all tasks.

13

Method

Seg.
(mIoU) ↑

Depth
(RMSE) ↓

Normal
(mErr) ↓

Boundary
(odsF) ↑

∆MTL ↑

SAK [42] w/o video
SAK [42]
Ours

DINOv3 [55] w/o video
DINOv3 [55]
3DMTL∗
Ours

59.93
59.41
58.97

59.73
59.72
59.65
60.74

0.4942
0.4718
0.4534

0.4650
0.4450
0.4403
0.4263

17.60
17.65
17.40

16.80
16.90
16.72
16.66

78.60
78.38
79.74

78.53
78.40
78.72
80.03

0.00
0.78
2.31

0.00
0.88
1.47
3.19

Table A12. Quantitative comparison of our method with ViT-B
backbone on NYUv2 dataset + extra video frames with multi-
ple views. ∗: We reproduce 3DMTL [32] with DINOv3 back-
bone. ∆MTL is computed using “SAK [42] w/o video” and “DI-
NOv3 [55] w/o video” as baseline, respectively.

Method

STL
MTL

BFCI [77]
TSP [63]
InvPT [71]

RADIO [48]
Ours

SAK [42]
Ours

DINOv3 [55]
Ours

Seg.

Normal Boundary
(mIoU) ↑ (RMSE) ↓ (mErr) ↓ (odsF) ↑

Depth

51.15
49.27

51.14
51.22
50.30

55.03
55.96

59.93
59.60

59.73
60.61

0.5792
0.5823

0.5186
0.5301
0.5367

0.5186
0.4970

0.4942
0.4535

0.4650
0.4376

19.77
19.92

18.92
18.78
19.00

18.49
18.36

17.60
17.34

16.80
16.63

77.35
75.88

77.98
76.90
77.60

77.97
79.35

78.60
79.95

78.53
80.38

∆MTL ↑

0.00
-1.72

3.89
3.26
2.47

6.33
8.32

11.11
13.47

13.26
15.69

Table A13. Quantitative comparison of our method with ViT-B
backbone to the SotA methods on NYUv2 dataset. ∆MTL is com-
puted using single-task learning “STL” as baseline.

Method

STL
MTL

TaskExpert [73]
BFCI [77]
MLoRE [69]
InvPT [71]

RADIO [48]
Ours

SAK [42]
Ours

DINOv3 [55]
Ours

Seg.

Normal Boundary
Sal
(mIoU) ↑ (mIoU) ↑ (maxF) ↑ (mErr) ↓ (odsF) ↑

PartSeg

80.25
76.76

78.45
77.98
79.26
77.33

78.06
78.21

81.88
81.94

81.46
82.10

70.54
65.26

67.38
68.19
67.82
66.62

68.13
69.20

74.30
75.22

74.11
75.06

84.54
84.39

84.96
85.06
85.31
85.14

85.18
85.20

84.79
84.90

84.71
85.18

13.57
13.98

13.55
13.48
13.65
13.78

13.59
13.50

14.02
13.72

13.81
13.67

74.22
70.37

72.30
72.98
74.69
73.20

72.64
75.82

74.09
77.76

73.94
77.64

∆MTL ↑

0.00
-4.04

-1.73
-1.31
-0.83
-2.28

-1.53
-0.20

0.83
2.57

2.52
2.69

Table A14. Quantitative comparison of our method with ViT-
B backbone to the SotA methods on PASCAL-Context dataset.
∆MTL is computed using single-task learning “STL” as baseline.

passes SAK [42] on three out of four tasks, while achieving
comparable segmentation performance. On the PASCAL-
Context dataset, our CvM again delivers comprehensive
gains for all three MTL encoders, demonstrating a similar
trend to the ViT-L backbone results. Detailed comparisons
are provided in Tab. A13 and Tab. A14.

14

Module

Params. (M)

FLOPs (T)

CvM
SAKEncoder
DINOv3Encoder

∼5
∼350
300

0.27
1.42
1.23

Table A15. Computational cost analysis for CvM with ViT-L
backbone. This Table contains both number of parameters for
MTL encoder and CvM, and FLOPs for a single forward on
NYUv2 dataset.

A3. Computational Cost Analysis

We analyze the computational overhead introduced by our
CvM by measuring the forward-pass FLOPs on the NYUv2
dataset with an input resolution of 448 × 576. Specifi-
cally, we evaluate the FLOPs for the SAK-based [42] and
DINOv3-based [55] MTL encoder with ViT-L backbone
and for our CvM, under the same experimental setting used
in the main paper for ViT-L backbone with two input views
and a batch size of 1. The FLOPs for the multi-teacher dis-
tillation module in SAK is excluded in the calculation. The
results are summarized in Tab. A15.

When integrated into MTL encoders, our CvM intro-
duces only 0.27 TFLOPs of additional computation, result-
ing in an increase of approximately 20% relative to the
encoder’s original cost, which is a modest computational
overhead. Despite the increased compute, our CvM yields
significant performance gains across all tasks, as demon-
strated in both quantitative and qualitative evaluations. This
trade-off reflects a favorable balance between efficiency and
accuracy: the added cost primarily stems from the multi-
view transformer and cost volume construction, which in-
ject valuable geometric priors and 3D consistency into the
MTL predictions. Furthermore, our CvM is designed as
a modular, lightweight extension hat can be appended to
any existing MTL encoder without requiring architectural
changes. Compared to prior work such as 3DMTL [32],
which incurs a similar level of computational overhead, our
CvM provides a more practical solution with better perfor-
mance for integrating 3D awareness into dense prediction
pipelines.

A4. More Visualizations

We provide additional qualitative comparisons between
different methods and our method on the NYUv2 and
PASCAL-Context datasets. Fig. A4 presents a visualiza-
tion sample from NYUv2, while Fig. A5 and Fig. A6 show
two examples from the PASCAL-Context dataset. We visu-
alize ground-truth and predictions of all tasks for each com-
pared methods in the figures. Since PASCAL-Context does
not include multi-view video data, we adopt the single-view
training setting for these experiments.

Despite the absence of video data for supervising the

Figure A4. Qualitative Comparisons on NYUv2. The first column shows the RGB image, while the remaining columns present either
the ground truth or model predictions. The last row shows the ground-truth of four tasks. The first to the fourth row shows the predictions
of SAK, Dinov3, Dinov3 trained with videos as multi-view data, and our method, respectively.

Figure A5. Qualitative Comparisons on PASCAL-Context. The first column shows the RGB image, while the remaining columns
present either the ground truth or model predictions. The last row shows the ground-truth of five tasks. The first to the third row shows the
predictions of SAK, Dinov3, and our method, respectively.

CvM module, our method still demonstrates clear advan-
tages in semantic tasks, and consistently produces higher-

quality predictions for geometric tasks. As shown in
Fig. A5, for semantic segmentation and human part seg-

15

Figure A6. Qualitative Comparisons on PASCAL-Context. The first column shows the RGB image, while the remaining columns
present either the ground truth or model predictions. The last row shows the ground-truth of five tasks. The first to the third row shows the
predictions of SAK, Dinov3, and our method, respectively.

mentation, SAK [42] and DINOv3 [55] struggle to distin-
guish the background from fine-grained regions such as the
subject’s arms and legs, while our model successfully re-
covers these areas. In the saliency task, the traditional MTL
model almost collapses the arm into a thin strip, whereas
our method preserves the structural integrity of the limb.
For edge and surface normal predictions, our CvM also
achieves more accurate results, producing high-quality out-
puts with sharper boundaries and reduced ambiguity around
the human body and the control bar of the glider. These re-
sults further validate the effectiveness of our CvM and high-
light its generalization in single-view settings.

16

