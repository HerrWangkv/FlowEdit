ViewBridge: Revisiting Cross-View Localization from Image Matching

Panwang Xia1* Qiong Wu1*

Haoyu Guo1 Yongxiang Yao1

Lei Yu2 Yi Liu1 Mingtao Xiong1 Xudong Lu3 Yi Liu1
Junjian Zhang2 Xiangyuan Cai2

5
2
0
2

v
o
N
9
1

]

V
C
.
s
c
[

2
v
6
1
7
0
1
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

Hongwei Hu2

Zhi Zheng3 Yongjun Zhang1 Yi Wan1†

1Wuhan University

2Ant Group

3The Chinese University of Hong Kong

* Equally contribution. † Corresponding author.
{xiapanwang, mabel wq, yi.wan}@whu.edu.cn

Abstract

Cross-view localization aims to estimate the 3-DoF pose
of a ground-view image by aligning it with aerial or satel-
lite imagery. Existing methods typically address this task
through direct regression or feature alignment in a shared
bird’s-eye view (BEV) space. Although effective for coarse
alignment, these methods fail to establish fine-grained and
geometrically reliable correspondences under large view-
point variations, thereby limiting both the accuracy and
interpretability of localization results. Consequently, we re-
visit cross-view localization from the perspective of image
matching and propose a unified framework that enhances
both matching and localization. Specifically, we introduce
a Surface Model that constrains BEV feature projection to
physically valid regions for geometric consistency, and a
SimRefiner that adaptively refines similarity distributions
to enhance match reliability. To further support research
in this area, we present CVFM, the first benchmark with
32,509 cross-view image pairs annotated with pixel-level
correspondences. Extensive experiments demonstrate that
our approach achieves geometry-consistent and fine-grained
correspondences across extreme viewpoints and further im-
proves the accuracy and stability of cross-view localization.

1. Introduction

Cross-view localization aims to estimate the 3 degrees of
freedom (3-DoF) pose of a ground-view image by aligning
it with aerial or satellite imagery, where the output typically
includes the location and yaw orientation. This task is es-
sential for visual positioning in GNSS-denied environments,
such as urban canyons and post-disaster areas. Applications
span autonomous navigation [13], urban planning [38], and
emergency response [9].

To tackle this problem, existing methods follow two major
directions. The first directly regresses the camera pose from

Figure 1. Cross-view localization and matching results. Top:
FG2 [32]. Bottom: Ours. Green arrows indicate ground-truth
poses, and blue arrows indicate predicted poses. Green lines denote
correct matches, while red lines denote incorrect ones. For clarity,
corresponding objects across views are highlighted with consistent
colors.

cross-view pairs to encode structural priors and learn spa-
tial correspondences [7, 33, 34, 40]. The second maps both
views into a shared space, such as bird’s-eye view (BEV),
where geometric alignment is more tractable [20, 22, 27, 32].
Although these approaches differ in formulation, they share
a common bottleneck: the need of reliable spatial corre-
spondences across different viewpoints. In regression-based
methods, correspondences quality directly determines lo-
calization accuracy; in BEV-based pipelines, it governs the
reliability of BEV representations, as incorrect correspon-
dences lead to degraded feature generation. Thus, the key to
improving localization lies in establishing geometrically con-
sistent correspondences across perspectives, i.e., cross-view
image matching.

Image matching defines how one view can be interpreted
from another, and is a cornerstone for tasks such as scene re-
construction, view synthesis, and cross-modal representation

1

 
 
 
 
 
 
learning. In the cross-view setting, effective image matching
not only improves localization accuracy, but also contributes
to broader cross-view understanding by enabling semantic
and geometric integration across perspectives. However, ex-
isting matching methods [2, 4, 8, 16, 23, 26], though success-
ful in standard image-pair settings, often struggle to handle
the extreme appearance and viewpoint variations between
ground and satellite images.

In this work, we revisit cross-view localization from the
perspective of image matching and propose a unified frame-
work that enhances both tasks (see Fig. 1). Building upon
BEV-based localization pipelines, we introduce two key
modules: (i) a Surface Model Mechanism that explicitly
estimates the vertically visible surface from the ground view,
ensuring BEV features are sampled from geometrically valid
and visually consistent regions; and (ii) a SimRefiner module
that refines the similarity distribution by jointly modeling
local spatial coherence and global correspondence context,
producing more reliable matches and stable pose estimation.
Together, these components enable geometry-consistent fea-
ture alignment and robust 3-DoF localization across drasti-
cally different perspectives.

Despite the importance of cross-view image matching,
it remains underexplored in existing benchmarks. To ad-
dress this gap, we introduce the first benchmark tailored for
ground-to-satellite matching: the Cross-View Fine-grained
image Match (CVFM) benchmark. CVFM is constructed by
sampling ground-view images from the DReSS dataset [31],
and generating dense pixel-level correspondences by pro-
jecting ground-view pixels onto satellite-view images using
ground-truth depth maps from the DReSS-D [40] dataset. To
ensure label quality, we manually select a high-fidelity sub-
set to serve as a reliable benchmark. CVFM contains 32,509
high-quality cross-view image pairs for evaluating image
matching algorithms under extreme viewpoint disparities,
and facilitates future research in geometry-aware cross-view
understanding. To summarize, our main contributions are as
follows:

• We revisit cross-view localization from an image-matching
perspective and present ViewBridge, a unified framework
that jointly improves localization and matching under
large viewpoint disparities, achieving state-of-the-art per-
formance on public benchmarks.

• We introduce a Surface Model Mechanism that constrains
BEV feature construction to physically valid surfaces, en-
abling semantically and geometrically consistent BEV
representations.

• We develop SimRefiner, a learnable module that refines
the similarity field by jointly modeling local and global
correspondence context, improving match reliability and
pose stability.

• We build CVFM, the first large-scale benchmark with
pixel-level ground-satellite correspondences for fine-

grained cross-view image matching, providing a standard-
ized evaluation for future research.

2. Related Work

Cross-View Localization has traditionally been approached
as a large-scale image retrieval problem [3, 12, 18, 28–
31], where the goal is to identify the most visually similar
satellite-view image for a given ground-view image. More
recently, research has shifted toward fine-grained estimation
of the camera’s spatial pose, enabling more precise localiza-
tion beyond coarse retrieval [6, 7, 17, 19–22, 27, 32–35, 40].
A major challenge in cross-view localization lies in the
drastic viewpoint differences between ground and satellite
imagery. One prominent line of work addresses this issue by
directly regressing the 3-DoF pose (location and orientation)
of the ground-view image using deep neural networks trained
on cross-view image pairs [7, 33, 34, 36, 40]. These methods
implicitly learn spatial correspondences and can exploit the
full visual content, but they require the network to effectively
model complex and diverse urban scenes. An alternative and
increasingly popular approach leverages a shared represen-
tation in the form of Bird’s Eye View (BEV), which cap-
tures a co-visible geometry between the ground and satellite
views [6, 20, 22, 27]. By transforming ground-view into the
BEV space, the model can alleviate the extreme viewpoint
gap. However, BEV representations also introduce chal-
lenges: ground images often suffer from occlusions caused
by buildings and vegetation, while the BEV-transformed im-
ages may contain distortions or lose important visual cues.
Recent advances [32] have attempted to mitigate these is-
sues by learning adaptive or view-aware BEV embeddings,
aiming to preserve semantic consistency while maintaining
the advantages of viewpoint alignment.

Image Matching under Extreme Viewpoint Variations
is a highly related task, and can be viewed as a subprob-
lem of general image matching. Traditional matching algo-
rithms [4, 16, 23] perform well when the viewpoint varia-
tion is small, such as matching different views of the same
building from the ground. However, their performance de-
grades significantly when the images are captured from dras-
tically different perspectives, such as ground versus satellite
views. Recent advances [2, 8, 25, 26] have introduced hy-
brid pipelines that jointly estimate point clouds alongside
feature matching. These methods leverage the predicted 3D
geometry to provide additional spatial cues, significantly im-
proving matching robustness under large viewpoint changes.
Furthermore, efforts [24] to expand existing datasets to in-
clude ground-aerial image pairs have shown to substantially
enhance model performance on cross-view matching bench-
marks.

Our method enables coarse ground-satellite image match-
ing using only 3-DoF supervision during training, which is
readily available in practice. The resulting coarse correspon-

2

dences provide strong priors for downstream fine-grained
matching and can significantly improve performance under
extreme viewpoint changes.

3. Methodology

Given a ground-view image Igrd and an satellite-view image
Isat that spatially covers the same region, the goal is to esti-
mate the 3-DoF camera pose p = [translation, orientation].
Here, the translation corresponds to the camera location in
the pixel coordinates of Isat, and the orientation denotes the
yaw angle of the ground-view camera.

3.1. Overview and Motivation

Overview. As illustrated in Fig. 2, our framework consists
of three stages: BEV feature construction, BEV feature
matching, and a final stage for pose estimation and pixel-
level matching. Given a ground-view panorama Igrd and an
satellite-view image Isat, we first extract image-space fea-
tures fgrd and fsat using a frozen DINOv2 [15] backbone,
followed by view-specific encoders that transform them into
a unified BEV space. For the ground view, we first build
a voxel grid around the camera and map ground-view fea-
ture into this 3D volumetric space by projecting each voxel
onto the image plane, where deformable attention samples
the relevant visual cues. The Surface Model (Sec. 3.2) then
predicts visible surface heights and aggregates valid voxels
into a compact 2D BEV map f bev
grd . For the satellite view,
fsat is directly projected onto a 2D BEV grid to obtain f bev
sat .
Next, a dense similarity matrix Sorig is computed between
grd and f bev
f bev
sat for cross-view BEV matching, which is refined
by the SimRefiner module (Sec. 3.3) to model local spa-
tial coherence and global correspondence context. Finally,
high-confidence correspondences are fed into a weighted Pro-
crustes solver to estimate the 3-DoF pose Ppred = [R, T ]. For
cross-view image matching, the predicted ground-view depth
map Depthl
grd is used to reproject BEV correspondences into
the image plane, establishing pixel-level correspondences
between ground and satellite views. The entire framework
is trained end-to-end using only 3-DoF supervision with
three loss functions (Sec. 3.4): the virtual correspondence
error loss LVCE for pose alignment, the matching loss LM
for correspondence supervision, and the height consistency
loss Lheight for geometric regularization.

Motivation. Recent works estimate the 3-DoF pose by
establishing cross-view correspondences in BEV space, con-
structing learnable BEV features through deformable at-
tention to bridge the large viewpoint gap. However, cor-
respondence reliability remains constrained by two major
challenges: geometric ambiguity in ground-view BEV con-
struction and limited modeling capacity for the similarity
distribution.

(i) Ground-view BEV construction. Projecting 3D sam-
pling points of different heights into the ground-view plane

requires identifying the true visible surface along each ver-
tical ray. Prior approaches simply select the layer with the
maximum attention weight, which lacks physical grounding
and often leads to incorrect height selection (e.g., points
floating in mid-air that do not lie on any physical surface,
whose features are essentially inherited from incorrect spatial
locations), thereby mixing features from semantically incon-
sistent regions. We propose a Surface Model Mechanism that
adaptively estimates surface height through bottom-up accu-
mulation of height-wise attention and thresholded volumet-
ric integration, inspired by volume rendering [5, 11, 14, 39].
This mechanism grounds BEV construction on physical sur-
faces, ensuring that features are sampled from geometrically
valid regions.

(ii) Similarity distribution modeling. The distribution of
the similarity matrix plays a decisive role in determining
the stability of the final pose estimation. Existing frame-
works usually treat it as a fixed outcome, for example by
directly selecting top-scoring pairs or applying simple dust-
bin reweighting, which overlooks the structural information
embedded in the distribution itself. We introduce SimRefiner,
a learnable refinement module that enhances the network’s
ability to model match reliability by jointly capturing local
spatial regularity and global relational structure. Through
this learned reasoning over the similarity distribution, the
model achieves more geometry-consistent correspondences
and consequently more robust localization.

3.2. Surface Model Mechanism

To enable accurate ground-to-BEV projection, we introduce
a Surface Model Mechanism that predicts the visible surface
height for each BEV cell, ensuring geometric accuracy and
semantic consistency.

Ground-view BEV encoding.

Following previous
works [10, 32], we construct a uniform 3D voxel grid cen-
tered at the ground-view camera. Each voxel corresponds
to a sampling point (x, y, z), where the height dimension
is discretized into M layers (for example, M = 11 cover-
ing [−10 m, 10 m]). Each voxel is geometrically projected
onto the ground-view feature map fgrd, where deformable
attention [42] samples multi-scale visual features to form a
grd ∈ RM ×N ×N ×C.
volumetric tensor ξ3D
Instead of simply selecting the height layer with the
maximum activation, we infer the visible surface through
a continuous accumulation process inspired by volume ren-
dering. A per-voxel confidence score is learned along the
height axis, and its cumulative distribution from bottom to
top indicates the likelihood of encountering a visible sur-
face. The first layer where the cumulative value surpasses a
learnable threshold is treated as the surface layer. Features
along the height dimension are then fused in a confidence-
weighted manner to obtain the final ground-view BEV fea-
grd ∈ RN ×N ×c, followed by a projection head for
ture f bev

3

Figure 2. Illustration of our framework. The model constructs BEV feature representations f bev
sat by projecting visual information
from ground-view and satellite-view images into learnable BEV point sets ξgrd and ξsat. These BEV features are then matched in BEV space
to estimate accurate 3-DoF poses, and the predicted depth reprojects matched points back into the image plane for pixel-level correspondence.

grd and f bev

dimensional alignment. This physically grounded mech-
anism ensures that each BEV cell aggregates information
from the most plausible surface region in the ground image.
Satellite-view BEV encoding and height indexing. For
the satellite view, which is inherently top-down, we directly
sample features onto a 2D BEV grid ξsat using the known
ground sampling distance (GSD), followed by a lightweight
projection network to obtain f bev

sat ∈ RN ×N ×c.

To provide weak supervision for surface estimation, we
use a pretrained monocular depth estimator (DepthAnything
v2-small [37]) to predict a relative depth map depthsat from
the satellite image. As this prediction lacks an absolute met-
ric scale, we apply a simple yet effective prior: the ground is
assumed to be approximately planar, and the ground-view
camera is positioned at a typical height of 2-3 m. Under
this assumption, the minimum depth value in depthsat is an-
chored to −3 m, treated as the local ground level, and the
remaining values are linearly scaled to approximate real-
world heights. Although this mapping is approximate due
to uncertainties in monocular estimation and camera place-
ment, it provides a practical pseudo-supervision signal for
guiding the ground-view surface prediction depthgrd. This
supervision encourages the Surface Model to learn height
representations that are both semantically meaningful and
spatially grounded.

Overall, the proposed Surface Model Mechanism intro-
duces learnable and physically interpretable height modeling

into BEV construction, ensuring that ground-view features
are projected from geometrically credible regions and lead-
ing to more stable and consistent cross-view alignment.

3.3. Matching Similarity Matrix Refinement

To enhance match reliability modeling, we propose SimRe-
finer, a module that refines the similarity matrix by captur-
ing both local spatial coherence and global correspondence
structure, leading to more stable similarity distributions and
improved pose estimation.

Initial similarity matrix. Given BEV features f bev
grd and
sat ∈ RN ×N ×c, we flatten them into patch sequences and
f bev
compute an initial similarity matrix using scaled cosine sim-
ilarity:

Sorig =

⊤

grd · f bev
f bev
sat
τ

∈ RN 2×N 2

,

(1)

where τ is a temperature parameter and N = 41. Each
row of Sorig represents the similarity scores between one
ground-view patch and all satellite-view patches.

Dual-branch residual correction. We design a dual-
branch refinement mechanism to model both fine-grained lo-
cal dependencies and long-range global relationships within
the similarity space.

(i) Local refinement. We reshape Sorig into a 3D similarity
cube Scube ∈ RN ×N ×N 2
, where each ground-view position
stores its complete similarity vector with the satellite view. A

4

compact 3-layer 3D convolutional network extracts spatially-
aware residuals:

∆local = Conv3D(Scube) ∈ RN 2×N 2

.

(2)

This branch enforces local structural regularity, ensuring that
nearby BEV patches exhibit consistent similarity patterns.

(ii) Global refinement. In parallel, a row-wise MLP is ap-
plied to Sorig to capture higher-order global correspondence
patterns:

∆global = MLP(Sorig) ∈ RN 2×N 2

.

(3)

This branch provides global relational reasoning, allowing
the model to contextualize each match within the broader
similarity landscape.

Residual fusion with soft confidence gating. The two
correction terms are fused through a soft confidence gating
mechanism:

Srefined = Sorig + α ⊙ (∆local + ∆global),

(4)

where α ∈ [0, 1]N 2×N 2
is a confidence map predicted by a
lightweight MLP. Each row of α shares a single confidence
value corresponding to the reliability of the query patch,
which is broadcast across all its candidate matches. This soft
gating adaptively adjusts the refinement strength according
to the confidence of each query patch, suppressing unstable
corrections while retaining the reliable ones.

Adaptive dustbin and normalization. To accommodate
unmatched regions, we append a learnable dustbin row and
column:

Sdustbin =

(cid:20)Srefined bcol
bθ

b⊤
row

(cid:21)

∈ R(N 2+1)×(N 2+1).

(5)

Doubly-stochastic normalization is then applied via row-
wise and column-wise softmax:

S = [Softmaxrow(Sdustbin) · Softmaxcol(Sdustbin)]1:N 2,1:N 2 ,
(6)
resulting in the final refined similarity matrix S, which pro-
vides both smooth probabilistic matching and reliable input
for downstream pose estimation.

Overall, SimRefiner enhances the model’s ability to rea-
son over the structure of the similarity distribution, convert-
ing raw similarity scores into spatially coherent and geomet-
rically reliable correspondences.

3.4. Loss Functions

The framework is trained end-to-end with a composite loss.
Following FG2 [32], we adopt the Virtual Correspondence
Error (VCE) loss LVCE to supervise pose estimation and
an InfoNCE-based matching loss LM to enhance feature
alignment. Detailed formulations of both terms follow [32]
and are provided in the supplementary material.

Figure 3. Projection of ground-view pixels onto the satellite image
in the CVFM benchmark. Colors represent pixel-wise correspon-
dences across views.

To regularize the predicted surface geometry, we intro-
duce a cross-view height consistency constraint. Let f bev
grd
and f bev
sat denote BEV features derived from ground-view and
satellite-view images, respectively. Each BEV cell ngrd in
f bev
grd is projected into f bev
sat using the ground-truth transforma-
tion Pgt, obtaining its corresponding coordinate n′
sat. From
the predicted surface maps depthgrd(·) and depthsat(·), the
loss minimizes the depth discrepancy between these cross-
view correspondences:

Lheight =

1
Ns

Ns(cid:88)

i=1

1
K

(cid:12)
(cid:12)depthgrd(ngrd) − depthsat(n′
(cid:12)

(cid:12)
(cid:12)
(cid:12),
sat)

(7)

where Ns is the number of sampled correspondences and
K = 100 normalizes the scale for stable optimization.

The overall training objective is:

L = LVCE + LM + Lheight.

(8)

4. Experiments

4.1. Datasets and Evaluation Protocols

We conduct extensive experiments on two mainstream pub-
lic cross-view localization datasets and our introduced fine-
grained cross-view image matching benchmark.

VIGOR [41] provides ground-view panoramas and satel-
lite images from four major U.S. cities. It defines two evalua-
tion protocols: (i) same-area, where both training and testing
samples are drawn from all cities; and (ii) cross-area, where
training is performed on two cities and testing on the remain-
ing two. Since no official validation split is available, we
randomly assign 20% of the training samples for validation
and use the remaining 80% for training.

DReSS-D [40] is a reprocessed and geometrically aligned
version of DReSS [31], containing paired ground-view
panoramas and satellite images from six globally distributed
cities. It follows the same evaluation protocols as VIGOR,
and we adopt the same 80%-20% training-validation division
within the official training set.

CVFM Benchmark is our newly proposed benchmark
for fine-grained cross-view image matching between ground
and satellite perspectives, offering the first large-scale evalu-
ation resource with dense pixel-level correspondences. All

5

Table 1. VIGOR test results. FG2† denotes our re-implementation, which achieves better performance than the originally reported results.
RANSAC results for FG2 and Ours are provided in the supplementary material. Best and second-best results are highlighted.

Same-area

Cross-area

Orientation (◦) ↓

Localization (m) ↓

Orien.

Methods

Known

Unknown

SliceMatch [7]
CCVPE [34]
DenseFlow [22]
HC-Net [27]
FG2† [32]
Ours
SliceMatch [7]
CCVPE [34]
DenseFlow [22]
FG2† [32]
Ours

Localization (m) ↓
Mean
5.18
3.60
3.03
2.65
2.10
1.89
6.49
3.74
4.97
3.90
3.11

Median Mean
2.58
1.36
0.97
1.17
1.03
0.97
3.13
1.42
1.90
2.22
1.31

-
-
-
-
-
-
25.46
12.83
11.20
7.07
8.65

Median Mean
-
-
-
-
-
-
4.71
6.62
1.59
1.83
2.69

5.53
4.97
5.01
3.35
2.73
2.33
7.22
5.41
7.67
4.96
4.19

Median Mean
2.55
1.68
2.42
1.59
1.49
1.34
3.31
1.89
3.67
2.76
2.26

-
-
-
-
-
-
25.97
27.78
17.63
11.07
12.56

Orientation (◦) ↓
Median
-
-
-
-
-
-
4.51
13.58
2.94
2.40
3.05

Table 2. DReSS-D test results. FG2† denotes our re-implementation. Best and second-best results are highlighted.

Same-area

Cross-area

Orientation (◦) ↓

Localization (m) ↓

Orien.

Methods

Known

Unknown

CCVPE [34]
FG2† [32]
Slice-Loc [40]
Ours
CCVPE [34]
FG2† [32]
Ours

Localization (m) ↓
Mean
2.83
1.72
2.10
1.60
3.01
4.09
2.94

Median Mean
0.98
0.76
0.82
0.73
1.02
1.98
1.49

-
-
-
-
14.44
8.16
8.47

Median Mean
-
-
-
-
7.94
1.54
1.62

5.91
2.68
3.99
2.65
6.05
5.19
4.22

Median Mean
1.87
1.50
1.52
1.40
2.23
3.10
2.37

-
-
-
-
37.39
10.13
12.58

Orientation (◦) ↓
Median
-
-
-
-
10.27
2.14
2.60

images are sourced from DReSS [31], while ground-truth
correspondences are generated by projecting 3D points from
the ground view into the satellite domain using DReSS-
D [40] depth supervision (see Fig. 3). To ensure that pro-
jections fall within valid satellite coverage, we apply a 30 m
spatial threshold to filter out-of-bounds pixels, and define
the remaining region as the valid area. Finally, three gradu-
ate students with expertise in computer vision rechecked all
candidate pairs to determine their suitability, resulting in a
high-quality benchmark comprising 32,509 image pairs.

Evaluation Metrics: For cross-view localization, we
report both mean and median errors in translation and ori-
entation under two configurations: (i) known orientation,
where ground-view panoramas are aligned northward, and
(ii) unknown orientation, where the heading is arbitrary.
For fine-grained image matching, we evaluate the percent-
age of correct correspondences under different pixel error
thresholds on the satellite image. Each method is expected
to output a set of matched coordinate pairs, denoted as
[(xgrd, ygrd) ↔ (xsat, ysat)]Nmch . We compute the percentage
of correct matches among Nmch matches under thresholds
of 5, 10, and 15 pixels based on the ground truth projection.

4.2. Implementation Details

On both the VIGOR and DReSS-D datasets, we define
41 × 41 grid points for ξgrd and ξsat, uniformly distributed
over a 71 m × 71 m area centered at the camera. Along the
vertical axis, we use M = 11 height layers ranging from
−10 m to 10 m. Following [10, 32], the ground-view BEV
encoder is composed of l = 6 stacked layers. We set the
temperature parameter in Eq. 1 to τ = 0.1. For the Virtual
Correspondence Error loss, we randomly sample Nv = 100
2D points from a BEV region of size Lv = 5 m. For the
matching loss and height loss (Eq. 7), the number of sampled
patch pairs is set to Ns = 1024. All models are trained using
the AdamW optimizer with a learning rate of 1 × 10−4, a
batch size of 48, and run for 100 epochs on 8 NVIDIA Tesla
V100 GPUs.

4.3. Results on cross-view localization

Quantitative results. We compare our method with recent
state-of-the-art cross-view localization approaches on the
VIGOR and DReSS-D benchmarks, as summarized in Tab. 1
and Tab. 2. In the Known Orientation configuration, our
method consistently achieves the lowest mean and median

6

Figure 4. Visualization of cross-view localization on VIGOR. Corresponding objects are highlighted with consistent colors for visual clarity.
Yellow lines indicate predicted matches. Since VIGOR does not provide pixel-level ground-truth correspondences, correctness cannot be
assessed directly; instead, obvious mismatches are marked with red circles for qualitative comparison.

localization errors on both datasets. These results demon-
strate that the proposed modules substantially enhance cross-
view feature alignment, enabling more accurate 3-DoF pose
estimation. Moreover, the small performance gap between
same-area and cross-area settings highlights the robustness
and generalization ability of our framework for real-world
deployment. In the more challenging Unknown Orientation
setting, our method again attains the best localization accu-
racy, outperforming the strongest baseline (FG2) by up to
0.8 m on VIGOR and 1.0 m on DReSS-D in mean translation
error. For orientation estimation, our model maintains com-
petitive accuracy, trailing FG2 by less than 3◦ on average
while achieving the lowest combined localization-orientation
error. It is worth noting that our re-implementation of FG2
(denoted as FG2†) achieves significantly better results than
those originally reported; all comparisons in Tab. 1 and
Tab. 2 are therefore made against this stronger baseline to
ensure fairness. Additional RANSAC-refined results for
FG2 and our method are provided in the supplementary
material.

Qualitative results. Fig. 4 provides a visual compari-
son between FG2 and our method on the VIGOR dataset.
For each sample, the leftmost column depicts the estimated
height map from the ground-view image, where indices 0-10
correspond to real-world heights from −10 m to 10 m. As
shown in Fig. 4(a), inaccurate height selection in FG2 causes
mismatches highlighted in red circles, where BEV grids mis-
takenly sample features from non-visible or semantically
incorrect regions. Our method, by explicitly estimating the
visible surface height, ensures that each BEV grid gathers
features from physically valid regions, leading to geometri-
cally consistent BEV representations and more stable pose
predictions. The color-marked corresponding regions in
Fig. 4 make it clear that our method maintains more consis-
tent alignment between the ground and satellite views. More
visualizations are provided in the supplementary material.

4.4. Results on cross-view image matching

Quantitative results. We evaluate our method on the pro-
posed CVFM benchmark against existing approaches capa-
ble of cross-view matching. LoFTR [23], SuperGlue [16],
and RoMA [4] are representative state-of-the-art image
matching methods. Aerial-MD [24] is a fine-tuned vari-
ant of Mast3r [8], trained on the aerial-MegaDepth dataset
for cross-view adaptation. For evaluation, we follow the
official setup of Aerial-MD by projecting each panoramic
image into three views with a 120◦ field of view, perform-
ing pairwise matching for each projection, and selecting
the top matches across all trials. FG2 [32] serves as a re-
cent BEV-based localization framework that implicitly learns
cross-view correspondences during training. All compared
methods use their released models, while our method is
trained on the VIGOR dataset. None of the methods are
trained on CVFM, and all are required to predict Nmch = 30
correspondences during evaluation. The final column in
Tab. 3 reports the proportion of matches located within the
valid region defined by ground-truth projections. As shown
in Tab. 3, our method achieves substantial improvements
across all error thresholds, demonstrating its ability to estab-
lish geometrically consistent and semantically meaningful
correspondences across diverse viewpoints. Additionally,
Aerial-MD ranks second, largely due to its pretraining on
the aerial-MegaDepth dataset, which contains ground-aerial
image pairs with pixel-level correspondences. This dataset
spans a wider cross-view range than conventional image
matching datasets, allowing better learning of geometric re-
lationships across perspectives. Additional results on dense
matching are provided in the supplementary material.

Qualitative results. Fig. 5 qualitatively illustrates the
advantage of our approach on the CVFM benchmark. Cross-
view image matching remains highly challenging due to
extreme viewpoint differences and partial visibility. While
previous methods such as FG2 project features into BEV
space and attempt direct correspondence search, the lack of

7

Figure 5. Cross-view image matching results on the CVFM benchmark. Green and red lines denote correct and incorrect matches.

Table 3. CVFM cross-view image matching results (measured
on the satellite image) using the top-30 matches. 1 pixel equals
approximately 0.12 m. Best in bold.

Method
LoFTR [23]
SuperGlue [16]
RoMa [4]
Aerial-MD [24]
FG2 [32]
Ours

≤5px↑ ≤10px↑ ≤15px↑ Valid
0.692
0.0%
0.228
0.0%
0.778
0.1%
0.422
1.5%
0.6%
0.997
3.1% 11.7% 24.0% 0.915

0.1%
0.2%
0.4%
5.4%
2.3%

0.3%
0.3%
0.8%
9.5%
5.0%

Table 4. Ablations on proposed modules in VIGOR Known orien-
tation setting. Best in bold.

Localization (m) Matching
Mean / Median
2.10 / 1.03
2.03 / 1.05

Methods
Surface mechanism
Base
Surface Model
Similarity refinement Mean / Median
Base
SimRefiner
Ours

2.10 / 1.03
2.03 / 1.01
1.89 / 0.97

≤15px
5.0%
20.2%
≤15px
5.0%
10.5%
24.0%

geometric grounding makes their matches visually plausible
but physically inconsistent. In contrast, our method explic-
itly constrains correspondence formation through surface
modeling, ensuring that matches originate from geometri-
cally valid regions in both views. As shown in Fig. 5, we
visualize the top-30 predicted correspondences, where green
and red lines denote correct and incorrect matches respec-
tively, determined by a 15-pixel threshold in the ground-truth
projection. This geometric constraint substantially improves
the physical correctness of correspondences and markedly re-
duces false positives, demonstrating that our model captures
a more faithful and interpretable cross-view relationship. Ad-
ditional visual comparisons of different matching methods
are provided in the supplementary material.

8

4.5. Ablation study

We conduct ablation studies on localization and matching
using the VIGOR and CVFM datasets to analyze the con-
tribution of each proposed component, with results summa-
rized in Tab. 4. The baseline follows the standard BEV-based
localization pipeline without our proposed modules.

Incorporating the Surface Model improves both localiza-
tion and matching performance by constraining BEV sam-
pling to geometrically valid regions, enhancing feature qual-
ity, and providing physically consistent surfaces for estab-
lishing cross-view correspondences. Adding the SimRefiner
further boosts performance by enforcing spatial coherence in
the similarity field and suppressing unreliable matches. The
two modules operate at different stages of the pipeline (BEV
construction and BEV matching), their effects are comple-
mentary, and jointly achieve the highest accuracy. Ablations
on the design choices within the Surface Model and Sim-
Refiner are provided in the supplementary material.

5. Conclusion

We revisited cross-view localization from an image-
matching perspective, emphasizing that accurate cross-view
correspondence is essential for localization under large view-
point disparities. To address this challenge, we proposed
ViewBridge, a unified framework that integrates two comple-
mentary modules: the Surface Model, which grounds BEV
construction on estimated surface geometry, and the SimRe-
finer, which refines similarity distributions to enhance match
reliability through local and global consistency. Trained only
with 3-DoF localization supervision, ViewBridge jointly
improves localization accuracy and cross-view matching ro-
bustness. Beyond the method, we introduced CVFM, the
first large-scale benchmark with manually verified pixel-
level ground-satellite cross-view correspondences, enabling
systematic evaluation of fine-grained matching algorithms.
Although our framework is not a traditional image-matching

method, it can still generate reliable cross-view correspon-
dences that facilitate cross-view alignment and semantic
understanding. More importantly, we believe this study will
inspire broader advances in cross-view perception and con-
tribute to future research toward unified, geometry-aware
scene understanding across diverse viewpoints.

References

[1] Eduardo Arnold, Jamie Wynn, Sara Vicente, Guillermo
Garcia-Hernando, Aron Monszpart, Victor Prisacariu, Dani-
yar Turmukhambetov, and Eric Brachmann. Map-free visual
relocalization: Metric pose relative to a single image.
In
European Conference on Computer Vision, pages 690–708.
Springer, 2022. 1

[2] Axel Barroso-Laguna, Sowmya Munukutla, Victor Adrian
Prisacariu, and Eric Brachmann. Matching 2d images in 3d:
Metric relative pose from metric correspondences. In Pro-
ceedings of the IEEE/CVF Conference on Computer Vision
and Pattern Recognition, pages 4852–4863, 2024. 2

[3] Fabian Deuser, Konrad Habel, and Norbert Oswald. Sam-
ple4geo: Hard negative sampling for cross-view geo-
localisation. In Proceedings of the IEEE/CVF International
Conference on Computer Vision, pages 16847–16856, 2023.
2

[4] Johan Edstedt, Qiyu Sun, Georg B¨okman, M˚arten Wadenb¨ack,
and Michael Felsberg. Roma: Robust dense feature matching.
In Proceedings of the IEEE/CVF Conference on Computer
Vision and Pattern Recognition, pages 19790–19800, 2024.
2, 7, 8

[5] Weiwei Fan, Xinyi Liu, Yongjun Zhang, Dong Wei, Haoyu
Guo, and Dongdong Yue. 3d wireframe model reconstruction
of buildings from multi-view images using neural implicit
fields. Automation in Construction, 174:106145, 2025. 3
[6] Florian Fervers, Sebastian Bullinger, Christoph Bodensteiner,
Michael Arens, and Rainer Stiefelhagen. Uncertainty-aware
vision-based metric cross-view geolocalization. In Proceed-
ings of the IEEE/CVF Conference on Computer Vision and
Pattern Recognition, pages 21621–21631, 2023. 2

[7] Ted Lentsch, Zimin Xia, Holger Caesar, and Julian FP Kooij.
Slicematch: Geometry-guided aggregation for cross-view
pose estimation. In Proceedings of the IEEE/CVF Conference
on Computer Vision and Pattern Recognition, pages 17225–
17234, 2023. 1, 2, 6

[8] Vincent Leroy, Yohann Cabon, and J´erˆome Revaud. Ground-
ing image matching in 3d with mast3r. In European Confer-
ence on Computer Vision, pages 71–91. Springer, 2024. 2,
7

[9] Hao Li, Fabian Deuser, Wenping Yin, Xuanshu Luo, Paul
Walther, Gengchen Mai, Wei Huang, and Martin Werner.
Cross-view geolocalization and disaster mapping with street-
view and vhr satellite imagery: A case study of hurricane ian.
ISPRS Journal of Photogrammetry and Remote Sensing, 220:
841–854, 2025. 1

[10] Zhiqi Li, Wenhai Wang, Hongyang Li, Enze Xie, Chong-
hao Sima, Tong Lu, Qiao Yu, and Jifeng Dai. Bevformer:
learning bird’s-eye-view representation from lidar-camera via

spatiotemporal transformers. IEEE Transactions on Pattern
Analysis and Machine Intelligence, 2024. 3, 6

[11] Yi Liu, Xinyi Liu, Panwang Xia, Qiong Wu, Yi Wan, and
Yongjun Zhang. Stereoinr: Cross-view geometry consistent
stereo super resolution with implicit neural representation.
arXiv preprint arXiv:2505.05509, 2025. 3

[12] Xudong Lu, Zhi Zheng, Yi Wan, Yongxiang Yao, Annan
Wang, Renrui Zhang, Panwang Xia, Qiong Wu, Qingyun
Li, Weifeng Lin, et al. Gleam: Learning to match and
arXiv preprint
explain in cross-view geo-localization.
arXiv:2509.07450, 2025. 2

[13] Will Maddern, Geoffrey Pascoe, Chris Linegar, and Paul
Newman. 1 year, 1000 km: The oxford robotcar dataset. The
International Journal of Robotics Research, 36(1):3–15, 2017.
1

[14] Ben Mildenhall, Pratul P Srinivasan, Matthew Tancik,
Jonathan T Barron, Ravi Ramamoorthi, and Ren Ng. Nerf:
Representing scenes as neural radiance fields for view syn-
thesis. Communications of the ACM, 65(1):99–106, 2021.
3

[15] Maxime Oquab, Timoth´ee Darcet, Th´eo Moutakanni, Huy Vo,
Marc Szafraniec, Vasil Khalidov, Pierre Fernandez, Daniel
Haziza, Francisco Massa, Alaaeldin El-Nouby, et al. Dinov2:
Learning robust visual features without supervision. arXiv
preprint arXiv:2304.07193, 2023. 3

[16] Paul-Edouard Sarlin, Daniel DeTone, Tomasz Malisiewicz,
and Andrew Rabinovich. Superglue: Learning feature match-
In Proceedings of the
ing with graph neural networks.
IEEE/CVF conference on computer vision and pattern recog-
nition, pages 4938–4947, 2020. 2, 7, 8

[17] Yujiao Shi and Hongdong Li. Beyond cross-view image re-
trieval: Highly accurate vehicle localization using satellite
image. In Proceedings of the IEEE/CVF Conference on Com-
puter Vision and Pattern Recognition, pages 17010–17020,
2022. 2

[18] Yujiao Shi, Liu Liu, Xin Yu, and Hongdong Li. Spatial-
aware feature aggregation for image based cross-view geo-
localization. Advances in Neural Information Processing
Systems, 32, 2019. 2

[19] Yujiao Shi, Xin Yu, Liu Liu, Dylan Campbell, Piotr Koniusz,
and Hongdong Li. Accurate 3-dof camera geo-localization
via ground-to-satellite image matching. IEEE transactions on
pattern analysis and machine intelligence, 45(3):2682–2697,
2022. 2

[20] Yujiao Shi, Fei Wu, Akhil Perincherry, Ankit Vora, and Hong-
dong Li. Boosting 3-dof ground-to-satellite camera localiza-
tion accuracy via geometry-guided cross-view transformer. In
Proceedings of the IEEE/CVF International Conference on
Computer Vision, pages 21516–21526, 2023. 1, 2

[21] Yujiao Shi, Hongdong Li, Akhil Perincherry, and Ankit Vora.
Weakly-supervised camera localization by ground-to-satellite
image registration. In European Conference on Computer
Vision, pages 39–57. Springer, 2024.

[22] Zhenbo Song, Jianfeng Lu, Yujiao Shi, et al. Learning dense
flow field for highly-accurate cross-view camera localiza-
tion. Advances in Neural Information Processing Systems,
36:70612–70625, 2023. 1, 2, 6

9

fine ground truth.
Vision, pages 397–415. Springer, 2024. 2

In European Conference on Computer

[36] Zimin Xia, Chenghao Xu, and Alexandre Alahi. Fine-grained
cross-view localization via local feature matching and monoc-
ular depth priors. arXiv preprint arXiv:2509.09792, 2025. 2,
4

[37] Lihe Yang, Bingyi Kang, Zilong Huang, Zhen Zhao, Xiao-
gang Xu, Jiashi Feng, and Hengshuang Zhao. Depth anything
v2. Advances in Neural Information Processing Systems, 37:
21875–21911, 2024. 4

[38] Junyan Ye, Qiyan Luo, Jinhua Yu, Huaping Zhong, Zhimeng
Zheng, Conghui He, and Weijia Li. Sg-bev: satellite-guided
bev fusion for cross-view semantic segmentation. In Proceed-
ings of the IEEE/CVF Conference on Computer Vision and
Pattern Recognition, pages 27748–27757, 2024. 1

[39] Dongdong Yue, Xinyi Liu, Yi Wan, Yongjun Zhang, Maoteng
Zheng, Weiwei Fan, and Jiachen Zhong. Nerfortho: Ortho-
graphic projection images generation based on neural radi-
ance fields. International Journal of Applied Earth Observa-
tion and Geoinformation, 136:104378, 2025. 3

[40] Yongjun Zhang, Mingtao Xiong, Yi Wan, and Gui-Song Xia.
Cross-view localization via redundant sliced observations
and a-contrario validation. arXiv preprint arXiv:2508.05369,
2025. 1, 2, 5, 6

[41] Sijie Zhu, Taojiannan Yang, and Chen Chen. Vigor: Cross-
view image geo-localization beyond one-to-one retrieval. In
Proceedings of the IEEE/CVF Conference on Computer Vi-
sion and Pattern Recognition, pages 3640–3649, 2021. 5,
6

[42] Xizhou Zhu, Weijie Su, Lewei Lu, Bin Li, Xiaogang
Wang, and Jifeng Dai. Deformable detr: Deformable trans-
formers for end-to-end object detection. arXiv preprint
arXiv:2010.04159, 2020. 3

[23] Jiaming Sun, Zehong Shen, Yuang Wang, Hujun Bao, and Xi-
aowei Zhou. Loftr: Detector-free local feature matching with
transformers. In Proceedings of the IEEE/CVF conference on
computer vision and pattern recognition, pages 8922–8931,
2021. 2, 7, 8, 6

[24] Khiem Vuong, Anurag Ghosh, Deva Ramanan, Srinivasa
Narasimhan, and Shubham Tulsiani. Aerialmegadepth: Learn-
ing aerial-ground reconstruction and view synthesis. In Pro-
ceedings of the Computer Vision and Pattern Recognition
Conference, pages 21674–21684, 2025. 2, 7, 8

[25] Jianyuan Wang, Minghao Chen, Nikita Karaev, Andrea
Vedaldi, Christian Rupprecht, and David Novotny. Vggt:
Visual geometry grounded transformer. In Proceedings of the
Computer Vision and Pattern Recognition Conference, pages
5294–5306, 2025. 2

[26] Shuzhe Wang, Vincent Leroy, Yohann Cabon, Boris
Chidlovskii, and Jerome Revaud. Dust3r: Geometric 3d
In Proceedings of the IEEE/CVF Con-
vision made easy.
ference on Computer Vision and Pattern Recognition, pages
20697–20709, 2024. 2

[27] Xiaolong Wang, Runsen Xu, Zhuofan Cui, Zeyu Wan, and
Yu Zhang. Fine-grained cross-view geo-localization using a
correlation-aware homography estimator. Advances in Neural
Information Processing Systems, 36:5301–5319, 2023. 1, 2, 6
[28] Qiong Wu, Yi Wan, Zhi Zheng, Yongjun Zhang, Guang-
shuai Wang, and Zhenyang Zhao. Camp: A cross-view
geo-localization method using contrastive attributes mining
and position-aware partitioning. IEEE Transactions on Geo-
science and Remote Sensing, 2024. 2

[29] Qiong Wu, Panwang Xia, Lei Yu, Yi Liu, Mingtao Xiong,
Liheng Zhong, Jingdong Chen, Ming Yang, Yongjun Zhang,
and Yi Wan. Cross-view image set geo-localization. arXiv
preprint arXiv:2412.18852, 2024.

[30] Panwang Xia, Yi Wan, Zhi Zheng, Yongjun Zhang, and Jiwei
Deng. Enhancing cross-view geo-localization with domain
alignment and scene consistency. IEEE Transactions on Cir-
cuits and Systems for Video Technology, 2024.

[31] Panwang Xia, Lei Yu, Yi Wan, Qiong Wu, Peiqi Chen, Liheng
Zhong, Yongxiang Yao, Dong Wei, Xinyi Liu, Lixiang Ru,
et al. Cross-view geo-localization with panoramic street-
view and vhr satellite imagery in decentrality settings. ISPRS
Journal of Photogrammetry and Remote Sensing, 227:1–11,
2025. 2, 5, 6, 1

[32] Zimin Xia and Alexandre Alahi. Fgˆ 2: Fine-grained cross-
view localization by fine-grained feature matching. In Pro-
ceedings of the Computer Vision and Pattern Recognition
Conference, pages 6362–6372, 2025. 1, 2, 3, 5, 6, 7, 8
[33] Zimin Xia, Olaf Booij, Marco Manfredi, and Julian FP Kooij.
Visual cross-view metric localization with dense uncertainty
In European Conference on Computer Vision,
estimates.
pages 90–106. Springer, 2022. 1, 2

[34] Zimin Xia, Olaf Booij, and Julian FP Kooij. Convolutional
cross-view pose estimation. IEEE Transactions on Pattern
Analysis and Machine Intelligence, 46(5):3813–3831, 2023.
1, 2, 6

[35] Zimin Xia, Yujiao Shi, Hongdong Li, and Julian FP Kooij.
Adapting fine-grained cross-view localization to areas without

10

ViewBridge: Revisiting Cross-View Localization from Image Matching

Supplementary Material

In this supplementary material, we present additional tech-
nical details, analyses, and experiments that further support
the contributions of the main paper:
1. Section A provides a detailed description of the CVFM
benchmark, including data collection, annotation proce-
dures, and pairing strategy.

2. Section B elaborates on the loss functions used in training
and clarifies several implementation details omitted from
the main paper.

3. Section C offers comprehensive ablations on our module
design. It includes a detailed examination of component
choices in Section C.1 and additional investigations of
the Surface Model in Section C.2.

4. Section D presents extended evaluations with RANSAC-

based refinement.

5. Section E analyzes orientation errors and discusses their

influence on localization performance.

6. Section F contains additional studies on cross-view image
matching, including the influence of the number of se-
lected matches (Section F.1) and dense matching results
(Section F.2).

7. Section G evaluates the cross-dataset transferability of

our method.

8. Section H discusses the limitations of cross-view image

matching in challenging scenarios.

9. Finally, Section I provides extra qualitative results for

both localization and image matching.

A. CVFM Benchmark Details

The CVFM (Cross-View Fine-grained image Match-
ing) benchmark is constructed using imagery from the
DReSS [31] and DReSS-D [40] datasets. The DReSS dataset
provides ground-view panoramas collected from cities across
multiple continents, while DReSS-D additionally includes
co-registered satellite images and per-pixel depth maps
aligned with these panoramas. We leverage the ground-
truth depth maps to project pixels from each ground-view
panorama into the satellite image space, thereby establishing
dense pixel-level correspondences between the two views.

To ensure geometric validity, we constrain the valid re-
gion to within 30 m of the ground camera center, excluding
distant, sky, and occluded regions. However, temporal dis-
crepancies between the ground panoramas and the 3D model-
rendered depth maps may still lead to structural inconsisten-
cies or partial occlusions (e.g., newly constructed buildings
or seasonal vegetation). To guarantee annotation quality, all
projected correspondences were manually inspected by three
graduate students with computer vision expertise. After this

verification, the final CVFM benchmark comprises 32,509
high-quality image pairs with reliable pixel-level correspon-
dences.

Fig. 1 shows representative examples of accepted and
rejected samples. The accepted examples exhibit precise
alignment between visible structures in both views, while
rejected ones contain geometric inconsistencies or missing
structures (highlighted in red). These examples illustrate
the annotation rigor and diversity of the CVFM benchmark,
which establishes a reliable testbed for fine-grained cross-
view image matching.

B. Loss Functions and Training Details

The entire framework is trained end-to-end with a compos-
ite loss that jointly optimizes geometric alignment, feature
correspondence, and surface estimation. Specifically, we
use three complementary objectives: (i) a Virtual Corre-
spondence Error (VCE) loss LVCE to supervise the predicted
3-DoF pose, (ii) a matching loss LM to enforce patch-level
alignment in BEV space, and (iii) a height consistency loss
Lheight to regularize the estimated surfaces. The overall loss
is defined as:

L = LVCE + LM + Lheight.

(1)

Virtual Correspondence Error (VCE). To supervise
the predicted pose Ppred = [R, T ], we adopt the Virtual
Correspondence Error [1], which measures the geometric
deviation between projected BEV points under predicted and
ground-truth transformations. A set of uniformly sampled
2D query points {ptsi}Nv
i=1 is defined within a square BEV
region of size Lv × Lv. Each point is projected into the
reference frame using both Ppred and Pgt, producing trans-
formed coordinates ptspred
i . The loss minimizes
the average Euclidean distance between these two sets:

and ptsgt

i

LVCE =

1
Nv

Nv(cid:88)

i=1

(cid:13)
(cid:13)ptspred
(cid:13)

i − ptsgt

i

(cid:13)
(cid:13)
(cid:13)2

.

(2)

This term directly constrains the spatial correctness of the
predicted transformation in BEV space.

Matching loss. To enhance cross-view feature alignment,
we follow [32] and supervise the similarity matrix using
ground-truth correspondences derived from Pgt. For each
ground patch ngrd = (x, y), we project its BEV coordinate
into the satellite frame to obtain its counterpart n′
sat. The re-
verse mapping nsat → n′
grd is constructed symmetrically. We
then apply two directional InfoNCE losses over the similarity

1

(a)

(c)

(b)

(d)

Figure 1. Representative examples from the CVFM benchmark. (a,b) Accepted samples showing precise pixel-level correspondences. (c,d)
Rejected samples containing structural misalignment or occlusion, with erroneous regions highlighted in red boxes.

matrix Sorig ∈ RN 2×N 2

:

Lgrd→sat

infoNCE = −

Lsat→grd

infoNCE = −



log



(cid:32)

log

1
Ns

1
Ns

Ns(cid:88)

i=1

Ns(cid:88)

i=1

Sorig ngrd,n′

sat

e
(cid:80)N 2

Sorig ngrd,j

j=1 e
Sorig n′
grd

,nsat

e
(cid:80)N 2
j=1 eSorig j,nsat

(3)



 ,

(cid:33)

.

(4)

The bidirectional matching loss is their average:

LM =

(cid:16)

1
2

Lgrd→sat
infoNCE + Lsat→grd

infoNCE

(cid:17)

.

(5)

This contrastive formulation encourages each BEV patch to
find its most consistent counterpart across views, improving
correspondence precision and match separability.

Height consistency loss. To regularize the predicted
height fields from both modalities, we impose a cross-view
consistency constraint. Using the same correspondences
ngrd ↔ n′
sat, we extract their estimated depths from the
ground and satellite surface maps and minimize their abso-
lute difference:

Lheight =

1
Ns

Ns(cid:88)

i=1

1
K

(cid:12)
(cid:12)depthgrd(ngrd) − depthsat(n′
(cid:12)

(cid:12)
(cid:12)
sat)
(cid:12) , (6)

where K = 100 normalizes the scale to stabilize training.
This loss enforces structural agreement between height pre-
dictions, reinforcing geometric consistency across views.

C. Ablation on Module Design

C.1. Detailed module design and selection

To further clarify the motivation and design rationale behind
our proposed modules, we conduct extended ablation studies

2

on both the Surface Model and SimRefiner. These experi-
ments aim to verify that the observed improvements are not
the result of ad-hoc additions, but rather stem from targeted
solutions to specific weaknesses in BEV-based cross-view
localization frameworks. All experiments are performed
on the VIGOR dataset under the known-orientation setting,
with identical seeds and training configurations. Results are
summarized in Tab. 1.

Motivation and problem analysis. Our preliminary in-
vestigation revealed two fundamental limitations in conven-
tional BEV-based localization pipelines: (1) the absence of
a mechanism to filter geometrically invalid BEV samples,
leading to feature contamination from non-visible or ele-
vated regions; and (2) the lack of structure-aware reasoning
within the similarity matrix, resulting in unstable or spa-
tially inconsistent match distributions. The Surface Model
and SimRefiner are explicitly designed to address these two
bottlenecks from complementary perspectives: BEV con-
struction and BEV matching.

Surface mechanism analysis. As detailed in the main
paper, the Surface Model operates on a 3D voxel grid and
aggregates information along the vertical dimension. Since
only a subset of these layers correspond to physically valid
surfaces (e.g., ground, rooftops), we experimented with dif-
ferent strategies to model vertical aggregation:
• Weighted surface: computes a soft weighted sum across

vertical layers.

• Accumulated surface: progressively integrates features
from bottom to top until the estimated visible surface is
reached.

As shown in 1, the accumulated variant yields lower localiza-
tion error and better interpretability, since it directly mimics
the physical accumulation of visible surfaces in real-world

Table 1. Extended ablations on module design under the VIGOR
known-orientation setting. We report mean and median localization
errors (in meters). Best results are highlighted in bold.

Table 2. Ablations on the assumed height in Surface Model in
VIGOR Known orientation setting. We report mean and median
localization errors (in meters). Best in bold.

Methods
Surface mechanism
Base: Max
+ Weighted surface
+ Accumulated surface
Similarity refinement
Base
+ Local only
+ Global only
+ SimRefiner (w/o conf)
+ SimRefiner (w/ conf)
Combination
Base: Accumulated surface
+ SimRefiner (w/o conf)
+ SimRefiner (w/ conf)

Same-area Cross-area

2.10 / 1.03
2.12 / 1.10
2.03 / 1.05

2.73 / 1.49
2.69 / 1.52
2.45 / 1.38

2.10 / 1.03
2.06 / 1.02
2.08 / 1.04
2.05 / 1.02
2.03 / 1.01

2.73 / 1.49
2.56 / 1.42
2.60 / 1.44
2.51 / 1.42
2.45 / 1.37

2.03 / 1.05
1.91 / 0.99
1.89 / 0.97

2.45 / 1.38
2.39 / 1.36
2.33 / 1.34

height fields. This variant is therefore adopted as our default
setting.

Similarity distribution refinement (SimRefiner). We
also investigate multiple internal configurations of the Sim-
Refiner module. It consists of two complementary refine-
ment branches, local and global, and a confidence gating:
• Local refinement: captures short-range spatial coherence

through 3D convolution in the similarity cube.

• Global refinement: models long-range structural depen-

dencies using a row-wise MLP.

• Confidence gating: adaptively weights correction strength

based on estimated patch-wise confidence.

The ablation results confirm that each component contributes
distinct benefits. Adding confidence gating stabilizes opti-
mization and further reduces cross-area localization error.

Joint module evaluation. Finally, we examine the com-
bined contribution of both modules. Integrating the SimRe-
finer on top of the Surface Model leads to the lowest overall
localization error, showing that geometric grounding and
probabilistic refinement are mutually reinforcing. In par-
ticular, the confidence gating within SimRefiner stabilizes
training and provides consistent improvements across both
same-area and cross-area settings.

C.2. Additional ablations on Surface Model

Selection on the assumed ground-to-camera height. As
described in the main paper, we set the minimum depth value
in the satellite-derived depth map to −3 m in the ground-view
camera coordinate system, following the common observa-
tion that the physical distance from the ground plane to the
camera center typically falls within 2-3 m. To evaluate the
sensitivity of our Surface Model to this assumption, we vary

Height.

−1 m
−2 m
−3 m
−4 m
−5 m

Same-area

Cross-area

Mean / Median Mean / Median

2.02 / 1.03
1.91 / 0.99
1.89 / 0.97
1.92 / 1.01
1.97 / 1.02

2.37 / 1.36
2.34 / 1.33
2.33 / 1.34
2.36 / 1.35
2.36 / 1.37

the pseudo ground height from −1 to −5 meters and report
the localization accuracy in Tab. 2.

Across both same-area and cross-area settings, the per-
formance remains stable over a broad range, and the best
results are achieved when the assumed height is close to
the real-world camera elevation. Larger deviations in either
direction cause slight degradation, likely because the BEV
feature sampling shifts away from geometrically valid vis-
ible surfaces. These results demonstrate that our Surface
Model is robust to height perturbations while still benefiting
from a physically meaningful initialization.

Influence of the Surface Model on Cross-View Match-
ing. To better understand how the Surface Model contributes
to matching performance, we conduct a detailed ablation
using base+SimRefiner as the baseline. We decompose the
Surface Model into two factors: (1) the method used to de-
termine the visible surface, and (2) the height consistency
loss constraint applied during training.

For (1), we compare three strategies for selecting the sur-
face depth: Base: Max, which takes the maximum-weighted
layer; Weighted, which uses a weighted average over lay-
ers; and Accumulated, our default design that identifies the
surface via cumulative visibility.

For (2), we additionally evaluate the effect of applying
height consistency loss during training under the Weighted
and Accumulated settings.

Results in Tab. 3 show that the accumulated strategy is
the most effective formulation for approximating the surface
geometry. Moreover, incorporating a height consistency
loss substantially improves fine-grained matching accuracy,
demonstrating that reliable surface estimation plays a central
role in establishing cross-view correspondences.

D. RANSAC-based Refinement Study

Following FG2 [32], we further evaluate the impact of ap-
plying RANSAC as a post-processing refinement during
inference. RANSAC serves as a geometric verification step
that refines the estimated 3-DoF pose based on the predicted
correspondences. It is applied only at test time with R = 100
iterations, an inlier threshold of 2.5 m, and 256 randomly

3

Table 3. CVFM cross-view image matching results (measured on
the satellite image) using the top-30 matches. 1 pixel equals ap-
proximately 0.12 m. * represents training with height consistency
loss. Best in bold.

Method
Base: Max
Weighted
Accumulated
Weighted*
Accumulated*

≤5px↑ ≤10px↑ ≤15px↑ Valid
10.5% 0.987
1.3%
9.0%
1.1%
0.986
1.6%
12.7% 0.705
15.7% 0.690
1.9%
3.1% 11.7% 24.0% 0.915

5.1%
4.2%
6.3%
7.5%

sampled correspondence pairs per iteration.

As summarized in Tab. 4, incorporating RANSAC con-
sistently improves both translation and orientation accuracy
across all protocols on the VIGOR benchmark. Under the
known-orientation setting, our method achieves mean local-
ization errors of 1.78 m (same-area) and 2.20 m (cross-area),
outperforming FG2-RANSAC by 0.18 m and 0.35 m, respec-
tively. In the more challenging unknown-orientation setting,
RANSAC further enhances both translation and rotation es-
timation: the same-area mean orientation error decreases
from 8.65◦ to 6.02◦, while the cross-area translation error is
reduced from 4.19 m to 3.79 m. These improvements demon-
strate that our predicted correspondences are geometrically
more consistent and robust for pose fitting.

Importantly, this refinement introduces only a marginal
computational overhead.
Inference is measured on an
NVIDIA Tesla V100 GPU setup with batch size = 1, where
the average runtime increases from 75.5 ms to 89.1 ms (less
than 20% additional latency) while delivering notable ac-
curacy gains. Given its low cost and consistent benefit,
RANSAC serves as a practical geometric refinement module
for our correspondence-based localization framework.

E. Discussion on orientation errors

Under the unknown-orientation setting, our method exhibits
slightly larger orientation errors than FG2, with mean and
median gaps within 3◦. To understand whether this discrep-
ancy affects practical usage, we further evaluate a simple but
realistic two-stage strategy commonly adopted in applica-
tions requiring high-precision orientation.

In practice, the orientation predicted in a first-stage
“unknown-orientation” localization is often sufficient to
bring the yaw error into a moderate range. Once the ori-
entation is roughly corrected, a second-stage model trained
under the known-orientation setting can be applied to re-
fine the final 3-DoF pose. This mimics real deployment:
the first stage provides a coarse orientation prior, and the
second stage performs precise localization conditioned on a
narrowed orientation range.

To simulate this scenario, we take our model trained un-

der the known-orientation configuration and evaluate it on
queries whose yaw deviation is artificially restricted to ±20◦
and ±30◦, respectively. These ranges are chosen to reflect
the observed error distribution from the unknown-orientation
results on VIGOR and DReSS-D.

As shown in Tab. 5, the known-orientation model main-
tains high localization accuracy under these limited-offset
conditions and outperforms FG2. This demonstrates that
although our orientation estimates are slightly less accurate
in the fully unknown case, this difference does not hinder
achieving high-precision localization in realistic usage. Once
a coarse orientation prior is available, even a simple two-
stage procedure effectively recovers strong accuracy.

F. Cross-View Image Matching Experiments

F.1. Influence of Number of Selected Matches

We further investigate the influence of the number of selected
top-Nmch matches on cross-view image matching accuracy.
During inference, the highest-similarity correspondences
predicted by the model are used to form sparse ground-
satellite matches. We vary Nmch from 10 to 100 and evaluate
the resulting projection accuracy on the CVFM benchmark
using the same setup as in the main paper.

As shown in Tab. 6, all metrics gradually decrease as
the number of matches increases. This trend suggests that
while including more correspondences provides broader cov-
erage, it also introduces lower-confidence pairs that slightly
degrade precision and valid ratio. Overall, the results remain
highly stable across different Nmch values, suggesting that
the similarity distribution is compact and well-calibrated,
and that most reliable matches are concentrated within the
top-ranked predictions.

In practice, there exists a trade-off between the number
of selected matches and the resulting geometric accuracy.
Users can flexibly adjust Nmch based on their precision re-
quirements or computational constraints. We set Nmch = 30
as the default configuration for all sparse matching and lo-
calization experiments, which achieves a favorable balance
between accuracy and efficiency.

F.2. Dense Cross-View Matching

We further extend our framework to evaluate its capability
for dense cross-view image matching. Inspired by recent
advances in joint depth estimation-matching [36], we com-
bine the predicted depth maps of ground-view panoramas
with the estimated 3-DoF poses to generate dense correspon-
dences between ground and satellite views. Specifically, we
use a frozen DepthAnything v2-small model [37] to predict
per-pixel metric depth for each ground panorama, which is
then converted into a 3D point cloud. Points located farther
than 35 m from the camera center are filtered out to suppress
noise from distant or sky regions. Using the predicted trans-

4

Table 4. Comparison with RANSAC on the VIGOR benchmark. FG2† denotes our re-implementation, which achieves slightly higher
accuracy than the originally reported results. RANSAC is applied only at inference time. Best and second-best results are highlighted.

Same-area

Cross-area

Orien. Methods

Time

Known

Unknown

FG2† [32]
Ours
FG2†-Ransac
Ours-Ransac
FG2† [32]
Ours
FG2†-Ransac
Ours-Ransac

74.2ms
75.5ms
88.8ms
89.1ms
74.2ms
75.5ms
88.8ms
89.1ms

↓ Orientation (◦)

↓ Localization (m)

↓ Localization (m)
Mean
2.10
1.89
1.96
1.78
3.90
3.11
3.45
3.08

Median Mean
1.03
0.97
0.96
0.91
2.22
1.31
1.89
1.57

-
-
-
-
7.07
8.65
6.03
6.02

Median Mean
-
-
-
-
1.83
2.69
1.23
1.20

2.73
2.33
2.55
2.20
4.96
4.19
4.49
3.79

Median Mean
1.49
1.34
1.40
1.28
2.76
2.26
2.39
2.01

-
-
-
-
11.07
12.56
9.89
10.59

↓ Orientation (◦)
Median
-
-
-
-
2.40
3.05
1.64
2.04

Table 5. Evaluation of a simulated two-stage localization setting. A model trained under the Known Orientation setting is tested on
queries with restricted orientation ranges (±20◦ and ±30◦) to mimic localization with a coarse orientation prior. FG2† denotes our
re-implementation with slightly higher accuracy than the originally reported model. Best results are highlighted.

Same-area

Cross-area

Orien.

Methods

Unknown ±20◦

Unknown ±30◦

FG2† [32]
Ours
FG2† [32]
Ours

↓ Localization (m)
Mean
2.34
2.15
2.76
2.62

Median Mean
1.20
1.32
1.47
1.40

3.31
3.01
5.03
4.59

Median Mean
2.23
1.85
3.35
2.69

3.03
2.60
3.45
3.02

Median Mean
1.69
1.49
1.96
1.71

3.71
3.41
5.42
4.79

↓ Orientation (◦)
Median
2.48
2.05
3.61
2.78

↓ Orientation (◦)

↓ Localization (m)

Table 6. CVFM cross-view image matching results using the differ-
ent top-Nmch matches. 1 pixel equals approximately 0.12 m.

Table 7. Dense cross-view image matching results on the CVFM
benchmark using 400K correspondences. 1 pixel equals approxi-
mately 0.12 m. Best and second-best results are highlighted.

Nmch
10
20
30
40
50
60
70
80
90
100

≤5px↑
3.0%
3.0%
3.1%
3.0%
3.0%
3.0%
3.0%
2.9%
2.9%
2.8%

≤10px↑ ≤15px↑ Valid
91.6%
24.4%
11.8%
91.6%
24.2%
11.8%
91.5%
24.0%
11.7%
91.2%
23.7%
11.6%
91.0%
23.4%
11.5%
90.7%
23.1%
11.4%
90.5%
22.7%
11.2%
90.3%
22.3%
11.1%
90.0%
21.9%
10.9%
89.8%
21.5%
10.7%

lation and orientation from our localization stage, along with
the top-30 high-confidence cross-view matches for scale esti-
mation, we project every valid ground pixel onto the satellite
image plane to obtain dense correspondence maps.

Quantitative results. We evaluate dense matching ac-
curacy on the CVFM benchmark using 400K projected cor-
respondences and compare our method against FG2 [32].
As shown in Tab. 7, our method significantly outperforms
FG2 across all pixel thresholds, demonstrating the advan-

5

Method
FG2 [32]
Ours
FG2-Ransac
Ours-Ransac

≤5px↑ ≤10px↑ ≤15px↑ Valid
5.0%
1.5%
0.892
9.4%
19.7% 31.9% 0.828
6.5%
1.6%
10.3% 0.892
5.5%
7.2% 21.7% 34.7% 0.828

tage of geometry-grounded BEV representations and refined
similarity distributions. When equipped with RANSAC-
based geometric refinement at test time, both methods show
improved precision, yet our framework maintains a clear
margin, achieving the highest accuracy under all evaluation
criteria. These results verify that the proposed modules not
only enhance localization but also enable more robust and
geometrically consistent dense correspondence estimation
under extreme viewpoint disparities.

Qualitative results. Fig. 2 presents representative visu-
alizations of dense cross-view image matching. For each
pair, the left column illustrates the dense matching map
between the ground-view panorama and the satellite image,
where color encodes the pixel-wise correspondence relation-

ship across the two views. The right column shows the
corresponding satellite projection obtained by reprojecting
all non-sky pixels from the ground panorama according to
the estimated 3D geometry, rendered with 40% transparency
for visual clarity. From these visualizations, the boundary
alignment and overlapping regions in the projected images
reveal that the dense matching results are geometrically co-
herent and show strong potential for fine-grained pixel-level
cross-view alignment.

Limitations. Although our framework exhibits promising
potential for dense cross-view image matching, its current
performance still falls short of practical deployment. The
accuracy of dense correspondences is largely constrained by
the quality of monocular depth estimated from panoramic
ground views. Existing depth estimators often struggle with
panoramic distortion and complex materials such as glass
fac¸ades or vegetation, leading to local geometric inconsis-
tencies when projecting ground pixels onto the satellite do-
main. These limitations hinder the reliability of fine-grained
alignment. Future work could explore cross-view depth opti-
mization or geometry-aware regularization to mitigate such
distortions and unlock the full potential of dense cross-view
image matching.

G. Cross-Dataset Transferability

To further evaluate the generalization ability of our frame-
work, we conduct a cross-dataset transfer experiment from
DReSS-D [40] to VIGOR [41]. The model is trained on
DReSS-D and directly tested on VIGOR without any fine-
tuning, forming a zero-shot transfer setting that examines
robustness under domain shifts in city layout, imaging con-
ditions, and data distribution.

As reported in Tab. 8, our method exhibits strong cross-
dataset generalization. In the known-orientation setting, it
achieves a mean localization error of 2.42 m, outperform-
ing FG2 by 0.16 m.
In the more challenging unknown-
orientation setting, our model reduces the mean translation
error from 4.88 m to 3.98 m, an improvement of nearly 20%.
Despite being trained on a different dataset, our model main-
tains accuracy close to its in-domain performance (1.89 m
vs. 2.42 m). These results suggest that the proposed Surface
Model and SimRefiner effectively provide geometry-aware,
transferable representations that generalize across diverse
urban domains.

H. Limitations of Cross-View Image Matching

Although our framework achieves strong localization accu-
racy and robust cross-dataset generalization, several limita-
tions remain in its image matching component. First, the
current design is not a strictly geometry-consistent matching
framework. Dense correspondences are generated under the
simplifying assumption that the ground-view camera center

Table 8. Cross-dataset transfer results on the VIGOR benchmark.
†† indicates models trained on the DReSS-D dataset and evaluated
on VIGOR in a zero-shot manner, without fine-tuning. All results
are reported under the same evaluation protocol as in Tab. 4.

Orien.

Methods

↓ Loc (m)

↓ Orien (◦)

Same-area

Known

Unknown

FG2
Ours
FG2††
Ours††
FG2
Ours
FG2††
Ours††

Mean Median Mean Median
-
2.10
-
1.89
-
2.58
-
2.42
7.07
3.90
8.65
3.11
11.76
4.88
13.47
3.98

-
-
-
-
1.83
2.69
2.01
2.22

1.03
0.97
1.29
1.26
2.22
1.31
2.52
1.96

is approximately 2-3 m above the ground. This assumption
has little impact on 3-DoF localization because only planar
projection is required, but it can introduce minor spatial bias
in pixel-level matching, particularly in scenes with signifi-
cant height variations or complex occlusions.

Second, monocular depth estimation from ground panora-
mas may cause point cloud deformation in regions with
reflective surfaces or dense vegetation. These geometric dis-
tortions propagate through the projection process and limit
the attainable precision of dense correspondences. Future re-
search could address these challenges by explicitly modeling
cross-view geometric relationships and jointly optimizing
depth, correspondence, and pose. Such unified optimization
may further strengthen the mutual benefits between localiza-
tion and dense image matching.

I. Additional Qualitative Results

We provide additional qualitative results to complement the
visualizations in the main paper.

Cross-view localization. Fig. 3 presents representative
examples of cross-view localization on the VIGOR dataset.
Each example includes the input ground-view panorama, the
corresponding satellite image, and the predicted pose overlay.
The top three rows show results under the known-orientation
setting, while the bottom three rows illustrate the more chal-
lenging unknown-orientation setting. Our method accurately
aligns the ground-view image with the correct satellite re-
gion, even under large viewpoint changes. It also maintains
consistent orientation estimation and precise translational
alignment across diverse urban scenes, demonstrating strong
robustness to severe appearance variations and geometric
distortions.

Comparison of image matching methods. Fig. 4 com-
pares different cross-view image matching methods evalu-
ated on the CVFM benchmark, including LoFTR [23], Su-

6

perGlue [16], RoMa [4], Aerial-Megadepth [24], FG2 [32],
and our approach. Green and red lines indicate correct and
incorrect correspondences, respectively, determined using a
15-pixel threshold. For the Aerial-Megadepth method, we
project the ground-view panorama into three perspective im-
ages with a 120° field of view, perform matching separately,
and then select the top 30 correspondences (out of 90 total)
to reproject back into the panorama domain for visualization.
Compared with existing methods, our approach achieves
superior performance in large ground-satellite viewpoint dif-
ferences, producing more reliable and spatially consistent
correspondences across wide baselines.

Additional cross-view image matching. Fig. 5 provides
more qualitative examples of our dense cross-view matching
results. The visualizations demonstrate that our method
maintains high geometric consistency and strong semantic
alignment between panoramas and satellite views, even in
challenging conditions such as occlusions, vegetation, and
large illumination differences.

Overall, these results reinforce the interpretability and
robustness of our framework in both localization and cross-
view image matching.

7

(a)

(c)

(e)

(g)

(i)

(k)

(b)

(d)

(f)

(h)

(j)

(l)

Figure 2. Qualitative results of dense cross-view image matching on the CVFM benchmark. Left: dense correspondence visualization. Right:
projection onto satellite view with 40% transparency.

8

(a)

(c)

(e)

(g)

(i)

(k)

(b)

(d)

(f)

(h)

(j)

(l)

Figure 3. Additional qualitative results on cross-view localization using the VIGOR dataset. The top three rows correspond to the known-
orientation setting, while the bottom three rows show results under the unknown-orientation setting.

9

LoFTR

LoFTR

SuperGlue

SuperGlue

RoMa

RoMa

Aerial-Megadepth

Aerial-Megadepth

FG2

Ours

FG2

Ours

Figure 4. Comparison of different cross-view image matching methods on the CVFM benchmark. Shown are LoFTR, SuperGlue, RoMa,
Aerial-Megadepth, FG2, and our method. For Aerial-Megadepth, ground panoramas are reprojected into three perspective images with a
120◦ field of view, matched separately, and the top 30 correspondences (out of 90) are reprojected back for visualization. Green and red
lines denote correct and incorrect correspondences under a 15-pixel threshold.

10

(a)

(c)

(e)

(g)

(i)

(k)

(b)

(d)

(f)

(h)

(j)

(l)

Figure 5. Additional examples of our cross-view image matching results on the CVFM benchmark. Each pair shows dense correspondences
between ground panoramas and satellite images, where green and red lines represent correct and incorrect matches under a 15-pixel threshold.

11

