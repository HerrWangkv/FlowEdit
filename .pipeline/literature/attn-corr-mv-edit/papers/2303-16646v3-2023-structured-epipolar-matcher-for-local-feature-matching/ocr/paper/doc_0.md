Structured Epipolar Matcher for Local Feature Matching

Jiahao Chang*, Jiahuan Yu*, Tianzhu Zhang†
University of Science and Technology of China

3
2
0
2

r
p
A
3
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
6
4
6
6
1
.
3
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

Local feature matching is challenging due to textureless
and repetitive patterns. Existing methods focus on using
appearance features and global interaction and matching,
while the importance of geometry priors in local feature
matching has not been fully exploited. Different from these
methods, in this paper, we delve into the importance of
geometry prior and propose Structured Epipolar Matcher
(SEM) for local feature matching, which can leverage the
geometric information in an iterative matching way. The
proposed model enjoys several merits. First, our proposed
Structured Feature Extractor can model the relative po-
sitional relationship between pixels and high-confidence
anchor points. Second, our proposed Epipolar Attention
and Matching can filter out irrelevant areas by utilizing
the epipolar constraint. Extensive experimental results on
five standard benchmarks demonstrate the superior perfor-
mance of our SEM compared to state-of-the-art methods.
Project page: https://sem2023.github.io.

1. Introduction

Local feature matching, which aims to find correspon-
dences between a pair of images, is essential for many im-
portant tasks in computer vision, such as Structure-from-
Motion (SfM) [34], 3D reconstruction [7], visual local-
ization [33, 38], and pose estimation [12, 27]. Given its
broad application, local feature matching has received sig-
nificant attention, leading to the development of many re-
search studies. Despite this, accurate local feature matching
remains a challenging task, particularly in scenarios with
poor texture, repetitive texture, illumination variations, and
scale changes.

Numerous methods [8,19,28,30,35] have been proposed
to overcome the challenges mentioned above, which can
be divided into two major groups: detector-based meth-
ods [2, 8, 9, 24, 28, 32] and detector-free methods [5, 10, 15,
19, 29, 30, 35, 48]. The detector-based approach consists of
three separate stages: first, extracting keypoints from the

*Equal contribution
†Corresponding author

Figure 1. With the help of anchor points (marked in red), we can
correctly match point A to point C and remove interference from
point B.

images; then, generating descriptors of the keypoints; and
finally, finding correspondences between keypoints using a
matcher. The performance of the detector-based method
highly relies on the quality of keypoints. Unfortunately,
reliable keypoint detection in textureless or repetitive tex-
ture areas is a highly challenging problem that limits the fi-
nal performance of detector-based methods. In comparison,
detector-free approaches build dense correspondences be-
tween pixels instead of extracted keypoints. Recent works
show that this method can handle poor textured regions bet-
ter and demonstrate excellent performance. Some recent
works [5, 16, 35, 46] leverage the Transformer architecture
and shows impressive performance. However, most of these
works use an all-pixel-to-all-pixel matching process, which
introduces irrelevant pixels and negatively affects the result
in some scenes, such as regions with repetitive textures.

Upon studying the previous matching methods, we have
identified two issues that cannot be ignored in obtaining
dense correspondences between images: (1) How to ex-
tract more distinguishable features in areas with poor
or repetitive textures. Existing methods focus on extract-
ing features from appearance, which is not distinguishable
enough. As shown in motivation Figure 1, points A, B and
C are similar in appearance, making it difficult to obtain ac-
curate correspondence. In contrast, textured anchor points
(marked in red) can easily match with the correct correspon-
dence through appearance. We have discovered an inter-
esting fact that by using the relative positional relationship
between point A and other anchor points, we can easily de-
termine the correct matching position of A. Therefore, it
is necessary to consider the relative positional relationship

1

 
 
 
 
 
 
(3) Extensive experimental results
the matching results.
on four challenging benchmarks show that our proposed
method performs favorably against state-of-the-art image
matching methods.

2. Related Work

This section provides a brief overview of the methods

related to local feature matching.
Local Feature Matching. The popular local feature match-
ing methods can be divided into two paradigms: detector-
based methods and detector-free methods. Detector-based
methods involve three main stages: feature detection, fea-
ture description, and feature matching. Hand-crafted lo-
cal features such as SIFT [22] and ORB [31] are the most
widely used. Recently, learning-based local features like
LIFT [47] and SuperPoint [8] have been shown to signif-
icantly improve performance compared to classical meth-
ods. Some researchers also focus on enhancing the feature
matching stage, representative works include D2Net [9],
R2D2 [28] and SuperGlue [32]. Nevertheless, detector-
based methods rely on keypoint detectors, which limits
the performance in challenging scenarios such as repet-
itive textures, weak textures, and illumination changes.
On the contrary, Detector-free approaches directly match
dense features between pixels without the local feature
detector. While classical methods [14, 23] exist, few of
them outperform detector-based methods. Learning-based
methods have revolutionized this field, with cost-volume-
based methods [19,30,42–44] and Transformer-based meth-
ods [5,16,35,46,48] leading the charge. While cost-volume-
based methods archive promising performance, the lim-
ited perceptual field of CNNs is its inescapable shortcom-
ing. Recently, Transformer-based methods overcome this
problem and leads the benchmark. Given that detector-free
methods have been shown to perform better in local feature
matching, we have chosen this paradigm as our baseline ap-
proach, and use our proposed new module to overcome the
challenging scenarios.
Geometry Prior in Local Feature Matching. The signif-
icance of geometric priors in local feature matching has
been explored in previous works. GeoWrap [3] uses a
learned pairwise warping to increase visual overlap be-
tween images. Toft et al. [41] propose a method to remove
perspective distortion based on single-image depth estima-
tion. RoRD [25] generate rotation-robust descriptors via
orthographic viewpoint projection. COTR [16] also esti-
mates scale by finding co-visible region, and uses recur-
sive zooming to enable the matcher to sense geometry scale.
Patch2Pix [50] uses the consistent with the epipolar geom-
etry of an input image pair to supervise the training. In our
research, we delve deeper into the role of geometric prior
in local feature matching and propose a novel and effective
method to leverage epipolar constraint and relative position

Figure 2. Using the epipolar geometry prior to calculate the can-
didate matching area of point D, we can exclude the influence of
point F on D.

with the anchor point during matching, which can help us
(2) How to filter out irrelevant
make better judgments.
regions as much as possible during the matching pro-
cess. Existing methods usually use Transformers for global
feature update and matching, which would make matching
process influenced by unrelated areas. As shown in motiva-
tion Figure 2, the correct match of point D is point E. If
point D aggregates the features of point F , it will confuse
the network to determine the final matching result. There-
fore, it is necessary to design a way to filter out the negative
influence of irrelevant areas such as F .

To address the aforementioned issues, we propose the
Structured Epipolar Matcher (SEM) with an Itera-
tive Epipolar Coarse Matching stage, which consists of
a Structured Feature Extractor and Epipolar Atten-
tion/Matching Module. In the Structured Feature Extrac-
tor, we select high-confidence matching pixels as anchor
points, and encode the relative position between each point
of the image and the anchor points in a scale and rotation in-
variant manner as a supplement to the appearance features,
making the features more discriminating. In the Epipolar
Attention/Matching Module, we consider the epipolar ge-
ometry prior to filter out candidate matching regions. First
we select points with high confidence, which is used to cal-
culate the relative pose of the camera. And then, we use
the epipolar area corresponding to each point as the valid
area (painted in blue in Figure 2) for feature interaction and
matching. The entire Iterative Epipolar Coarse Matching
process is iterated to gradually optimize the matching re-
sults.

The contributions of our method could be summarized
into three-fold: (1) We proposed a novel Structured Epipo-
lar Matcher (SEM), which includes a Structured Feature Ex-
tractor and Epipolar Attention/Matching Module in a uni-
fied architecture. (2) We design the Structured Feature Ex-
tractor, which can generate structured feature to comple-
ment the appearance features, making them more discrimi-
nating. Also, we design Epipolar Attention/Matching Mod-
ule, which uses epipolar geometry prior to filter out irrel-
evant matching regions as much as possible, and Iterative
Epipolar Coarse Matching process will gradually optimize

2

information in handling challenging scenes.
Iterative Optimization.
Iterative optimization is a com-
mon paradigm in computer vision and has been explored
in many previous work [16, 36, 37, 40, 43, 44]. For exam-
ple, RAFT [40] iteratively updates a flow field through a
recurrent unit that performs lookups on the correlation vol-
umes, ACNe [36] uses an robust iterative optimization to
build permutation-equivariant network, and NeuralBF [37]
proposes an iterative bilateral filtering with learned kernels
for instance segmentation on point clouds. The iterative
optimization is also deployed by some works in local fea-
ture matching, such as PDC-Net [44], GLU-Net [43] and
COTR [16]. In this work, we follow this tried and tested
paradigm and combine it with geometry priors.

3. Our Approach

In this section, we introduce our proposed Structured
Epipolar Matcher (SEM) for local feature matching. The
overall architecture is illustrated in Figure 3. Here we first
present the overall scheme of SEM in Section 3.1. In Sec-
tion 3.2, we describe our Iterative Epipolar Coarse Match-
ing in detail. Then we explain our Structured Feature Ex-
tractor in Section 3.3 and our Epipolar Attention/Matching
in Section 3.4. At last, Section 3.5 states the loss used in
our SEM.

3.1. Overview

As shown in Figure 3, the proposed SEM mainly consists
of two stages, including a Iterative Epipolar Coarse Match-
ing stage and refine Matching stage. Here we provide a
concise overview of the complete process. For a pair of in-
put images, reference image Iref and source image Isrc, we
first use a Feature Pyramid Network (FPN) [21] to extract
multi-level features of each image {f ref
1/i }. Then the
feature maps with the size of 1/32 and 1/8 are sent into
the Iterative Epipolar Coarse Matching stage. With the help
of 1/32 feature maps, coarse matching matrix M are ob-
tained from the feature maps with the size of 1/8 through a
Structured Feature Extractor, Epipolar Attention and Epipo-
lar Matching. Finally, we refine our coarse matching results
in refine matching, which is the same as LoFTR [35].

1/i , f src

3.2. Iterative Epipolar Coarse Matching

Considering that global feature can help fine feature to
locate correct matching area, we use a multi-level strat-
egy [48] in Iterative Epipolar Coarse Matching. First, we
apply one self-and-cross attention layer on the feature maps
{f ref
1/32} and one self-and-cross linear attention layer
on the feature maps {f ref
1/8 , f src
1/8}. After that, features at
two scales are updated from each other. This progress can

1/32, f src

be described as following:

ˆf t
1/32 = f t
ˆf t
1/8 = f t

1/32 + Conv1×1(Down(f t
1/8 + Conv1×1(Up(f t

1/32)), t ∈ {ref, src}

1/8)), t ∈ {ref, src}

1/32 and ˆf t

(1)
where ˆf t
1/8 denotes the fused features with the
size of 1/32 and 1/8. The purpose of the initialization is
to establish the global connection in image or cross im-
ages. Next, we enter the process of iterative matching. Dur-
ing iterative process, f ref
1/32 and f src
1/32 are updated by self-
and-cross attention layers to mainatin the global connec-
tion. Coarse matching matrix M ∈ RHW ×HW is initial-
ized by computing pointwise similarity from flattened f ref
1/8
and f src

1/8 and a dural-softmax operator [35]:

S(i, j) = τ ⟨f ref

1/8 (i), f src

1/8(j)⟩,

M (i, j) = softmax(S(i, :))(i, j) · softmax(S(:, j))(i, j),
(2)
where i is a pixel in image Iref and j is a pixel in image
Isrc. τ means the temperature coefficient. S ∈ RHW ×HW
is the similarity matrix. As features on appearance, f ref
1/8
and f src
1/8 are supplied by structured feature from Structured
Feature Extractor and become more discriminating. And
then, in Epipolar Attention, we interact f ref
1/8 via
cross attention within corresponding epipolar banded area,
which will be detailed in Section 3.4. After updating fea-
tures between different scales, in Epipolar Matching, we use
f ref
1/8 and f src
1/8 to rewrite matching matrix M along epipolar
banded areas, which is a sparse similarity calculation with a
low computational cost. After several iterations of epipolar
matching, we obtain accurate coarse matching results.

1/8 and f src

3.3. Structured Feature Extractor

As human beings, when we search for correspondences
between a pair of images, we do not just compare pixels.
Instead, we first look for conspicuous and easily matched
anchor points in the images. By utilizing the relative posi-
tional relationships between pixels and anchor points, hu-
man beings can easily overcome the challenges posed by
textureless and repetitive texture areas. This process is also
inspiring for learning-based approaches. As shown in Fig-
ure 1, even though the appearance features of points B and
C are not discriminating enough, suitable anchor points can
be selected, and the relative positions can be utilized to build
structured features, which can compensate for the shortage
of appearance features, resulting in better correspondences
in textureless and repetitive texture regions.

We propose the Structured Feature Extractor for
above purpose. First we define the confidence of correspon-
dence:

conf(pi) = max {M (i, j) | j ∈ {1, 2, · · · , HW }} ,

(3)

3

Figure 3. The architecture of our SEM. Our SEM consists of two stages: Iterative Epipolar Coarse Matching stage and refine Matching
stage. Here, “Attention” means vanilla self-and-cross attention, “Linear Attention” means linear self-and-cross attention. Please refer to
the text for detailed architecture.

spondences, we randomly select NA pairs as anchor points
(marked in red), denote as

(cid:110)(cid:16)

Aref =

xref
i
Asrc = {(xsrc

, yref
i
, ysrc
i

i

(cid:17)

| i = 1, 2, · · · , NA

(cid:111)

,

(4)

) | i = 1, 2, · · · , NA} .

Without loss of generality, we talk about the reference fea-
ture map f ref . For any point Q in reference image whose
coordinate is (x, y), we calculate the coordinate differences
and Euclidean distances from Q to all anchor points:

Figure 4. The schematic of our Structural Feature Extractor. We
take the black point to examplify the construction of our structural
feature, and we show the way to fuse appearance feature and struc-
tural feature. The red points means the selected anchor points.

where pi is the pixel in reference image. As shown in Fig-
ure 4, given two image feature maps, f ref and f src, we
first refer to matching matrix M to find high-confidence
correspondence over a threshold of σh. Among these corre-

∆X ref =

(cid:16)

x − xref

1

, x − xref

2

(cid:16)

y − yref
(cid:113)

1

∆Y ref =

Dref =

, y − yref

2

(cid:17)

,

, · · · , x − xref
NA
(cid:17)

, · · · , y − yref
NA

,

(∆X)2 + (∆Y )2 =

(cid:16)

dref
1

, dref
2

, · · · , dref
NA

The structured feature f ref
sf

is then defined as

n = norm (cid:0)∆X ref (cid:1) ,
∆X ref
n = norm (cid:0)∆Y ref (cid:1) ,
∆Y ref
n = norm (cid:0)∆Dref (cid:1) ,
Dref
f ref
sf (x, y) = ∆X ref

n ∥∆Y ref

n

∥Dref
n ,

(cid:17)

.
(5)

(6)

where ∥ is concatenate operation, norm is the L1 normaliza-
tion operation. f src
sf (x, y) is calculated by similar process.

4

  Epipolar AttentionIterative Epipolar Coarse Matching  MRefine MatchingStructural Feature ExtractorMAttentionLinear AttentionInitializeAttentionUpdate Iterative Epipolar Coarse Matching× ×C × ×C Feature UpdateFeature UpdateIteration Ending × ×C × ×C Epipolar MatchingR,TAnchorMMatching MatrixMutual UpdateStructured Feature ExtractorCCNormMLPNormMLPAppearance FeatureStructured FeatureStructured FeatureAppearance FeatureConcatenateCWe think of some “good” points that are easily to match
correctly. With the help of epipolar geometry prior, these
“good” points can filter out irrelevant areas and reduce can-
didate regions for other points. Next, we will introduce the
preliminaries of attention mechanism and epipolar line in
Section 3.4.1. Finally, we states our epipolar attention and
matching in Section 3.4.2.

3.4.1 Attention and Epipolar Line

Vanilla attention calculation can be devided into 3 steps. In-
puts are converted to query Q, key K and value V by MLPs.
To start with, the attention map is computed by dot produc-
tion from query Q and key K. After the softmax operator,
the attention map becomes the weight matrix. Finally, the
output is weighted sum of value V with the weight matrix
above. The whole process can be expressed as

Attention(Q, K, V ) = softmax(QK T )V.

(8)

The attention map can produce high computational and
memory consumption, which is overwhelming for computer
vision tasks. To resolve the problem above, Katharopou-
los [17] propose linear attention, which approximates the
softmax operator with the product of two kernel functions
ϕ(·) = elu(·) + 1 and uses the commutative law of matrix
multiplication:

Linear attention(Q, K, V ) = ϕ(Q)(ϕ(K T )V ),

(9)

However, some experiments [4, 11] have proved that linear
attention will cause a slight decline in model performance.
In Figure 6, P is a point in the real world, P0 and P1 is
a pair of matching points, which are also the projections of
P on the reference and source image. M and N are optical
centers of the reference and source camera. N0 is the pro-
jection of N on the reference image. M1 is the projection of
M on the source image. N0 and M1 are a pair of epipolar
points. P0N0 and P1M1 are a pair of epipolar lines. Ac-
cording to epipolar constraint, for any point in P0N0, its
matching point on the source image will definitely fall on
P1M1.

Figure 5. After scaling and rotating the image, the relative posi-
tional relationship between the anchor points (marked as red) and
the given point (marked as black).

Figure 6. The illustration of our Epipolar Attention and Epipolar
Matching.

Why do we need D and L1 normalization to model the
relative position instead of only using ∆X and ∆Y ? A
suitable structured feature should satisfy both scaling in-
variance and rotational invariance. As shown in Figure 5,
when an image is resized, ∆X, ∆Y and D are all scaled
proportionally. A L1 normalization can solve the problems
caused by scaling variation and make the structured feature
more robust. Also, considering the rotation of the images,
∆X and ∆Y will also change despite the normalization.
This is the motivation why we introduce D, which is rota-
tional invariant with the normalization.
Finally, the fused feature f src

f used can be obtained by ap-
plying a MLP to fuse the appearance feature and structural
feature:

f used(x, y) = MLP (cid:0)f src(x, y)∥f src
f src

sf (x, y)(cid:1)

(7)

3.4.2 Epipolar Attention and Matching

3.4. Epipolar Attention and Matching

Existing methods mostly perform global interaction be-
tween reference and source images, which will introduce
In Figure 2, the point F has an
irrelevant noisy points.
negative impact on the matching result of point D. There-
fore, we attempt to remove irrelevant regions during fea-
ture updating and matching as soon as possible. But how?

In Figure 6, given Mating Matrix M , we first pick up
“good” matching pairs whose confidence is above a thresh-
old σh. With these matching pairs, we can obtain the rel-
ative pose of two images {R, T }. Without loss of gen-
erality, we take the point P0 as an example to show the
way to find the candidate matching area of P0. The coor-
dinate of P0 on the reference image is (x, y)T . Then we
find a point (cid:101)P on M P whose reference camera coordinate
is K −1
ref ·(x, y, 1)T , where Kref denotes the intrinsics of the

5

Epipolar Attention/MatchingM010000R,TReference ImageSource Image01Attention/Matching1reference camera. And the source camera coordinate of (cid:101)P
is R · K −1
ref · (x, y, 1)T + T . Project (cid:101)P to the source image
plane and we get (cid:101)P1. The coordinate of (cid:101)P1 on the source
image c

is

(cid:101)P1

p

(cid:101)P1

c
(cid:101)P1

= Ksrc · (R · K −1
ref · (x, y, 1)T + T ),
(1)
(0)

p

p

= (

(cid:101)P1

(cid:101)P1

,

p

(cid:101)P1

(2)

p

(cid:101)P1

(2)

),

(10)

where Ksrc is the intrinsics of the source camera. Mean-
while, the coordinate of M1 on the source image cM1is

pM1 = Ksrc · T,
pM1(1)
pM1(2)

cM1 = (

,

pM1(0)
pM1(2)

).

(11)

Now we can easily get the slope k and intercept b of M1 (cid:101)P1:

k =

p

(cid:101)P1

p

(cid:101)P1

(1) − pM1 (1)
(0) − pM1 (0)

,

(12)

b = pM1 (1) − k · pM1 (0).
Considering that the initial relative pose {R, T } may be in-
accurate, we expand the epipolar region to a banded region
with tolerance s0, whose boundaries can be represented as
{k, b − s0} and {k, b + s0}. At this point, we finally locate
the candidate matching area of P0. The candidate match-
ing area of points on the source image can be obtained
in the similar way. Each point performs cross attention
with points in its corresponding candidate region. For later
updating matching matrix M , each point is also matched
against points in its corresponding candidate region.

3.5. Loss Function

Our loss function mainly includes two parts, iterative
coarse matching loss and refine matching loss.
Iterative
coarse matching loss Li is mainly used to supervise the
matching matrix M updated by each iteration:

Li =

(cid:88)

−

k

1
(cid:12)
(cid:12)M gt
c

(cid:12)
(cid:12)

(cid:88)

(i,j)∈M gt
c

log M k(i, j),

(13)

where M gt
is the ground truth matches at coarse resolution.
c
M k(i, j) denotes the predicted matching matrix in the k-th
iteration. Fine matching loss Lf is a weighted L2 loss same
as LoFTR [35]:

Lf =

1
(cid:12)
(cid:12)M gt
(cid:12)

f

(cid:12)
(cid:12)
(cid:12)

(cid:88)

(i,j)∈M gt
f

1
σ2(i)

∥j − jgt∥2,

(14)

where M gt
is the ground truth matches at fine resolution
f
and σ2(i) means the total variance of the heatmap. Our
final loss is:

Ltotal = Li + Lf .

(15)

6

4. Experiments

This section presents the comprehensive evaluation of
our SEM through a series of experiments. To begin with,
we describe the implementation details, and then we con-
duct experiments on four widely-used standard benchmarks
for image matching. Moreover, a range of ablation studies
are conducted to validate the effectiveness of each individ-
ual component.

4.1. Implementation Details

Our SEM was implemented using PyTorch [26] and was
trained on the MegaDepth dataset [20]. During the train-
ing phase, we input images with a size of 832 × 832. Our
CNN extractor is a deepened ResNet-18 [13] with features
at 1/32 resolution. We set the band width s0 in Epipolar At-
tention to 10, and the number of anchor point NA in Struc-
tured Feature Extractor is set to 32. The matching threshold
σh in Iterable Epipolar Coarse Matching equals to 0.5, and
the threshold in the matching module before refinement is
set to 0.2. We use 4 iterartions in Iterative Epipolar Coarse
Matching module. Our network is trained for 15 epochs
with a batch size of 8, using the Adam [18] optimizer with
an initial learning rate of 1 × 10−3.

Table 1. Evaluation on HPatches [1] for homography estimation.

Category

Method

Detector-based

Detector-free

D2Net [9]+NN
R2D2 [28]+NN
DISK [45]+NN
SP [8]+SuperGlue [32]
Patch2Pix [50]
Sparse-NCNet [29]
COTR [16]
DRC-Net [19]
LoFTR [35]
PDC-Net+ [44]
SEM(ours)

Homography est. AUC
@3px @5px @10px
35.9
23.2
63.9
50.6
64.9
52.3
68.3
53.9
59.2
46.4
54.2
48.9
57.7
41.9
56.2
50.6
75.6
65.9
76.8
66.7
79.0
69.6

53.6
76.8
78.9
81.7
73.1
67.1
74.0
68.3
84.6
85.8
87.1

matches

0.2K
0.5K
1.1K
0.6K
1.0K
1.0K
1.0K
1.0K
1.0K
1.0k
1.0K

4.2. Homography Estimation

Dataset and Metric. HPatches [1] is a widely used
benchmark for evaluating image matching algorithms. In
line with the methodology presented in [9], we have se-
lected 56 sequences featuring significant viewpoint changes
and 52 sequences with substantial illumination variation to
assess the performance of our SEM, which was trained on
the MegaDepth [20] dataset. We have adopted the same
evaluation protocol used in the LoFTR approach [35]. In
terms of metrics, we report the area under the cumulative
curve (AUC) of the corner error distance up to 3, 5, and 10
pixels. In addition, we have limited the maximum number
of output matches to 1,000 as LoFTR [35].

Results. Table 1 shows that our SEM sets a new state-of-
the-art and notably performs better on HPatches [1] under
all error threshold. This is a strong demenstration of the
effectiveness of our method. SEM outperforms the previ-

Table 2. Evaluation on MegaDepth [20] for outdoor relative posi-
tion estimation.

Category

Method

Detector-based

Detector-free

SP [8]+SuperGlue [32]
SP [8]+SGMNet [4]
DRC-Net [19]
PDC-Net+(H) [44]
LoFTR [35]
MatchFormer [46]
QuadTree [39]
ASpanFormer [5]
SEM(ours)

Pose estimation AUC
@5◦ @10◦ @20◦
73.6
59.0
42.2
73.6
59.0
40.5
58.3
42.9
27.0
76.1
61.9
43.1
81.2
69.2
52.8
81.8
69.7
53.3
82.2
70.5
54.6
83.1
71.5
55.3
83.7
72.9
58.0

Method

Category

Table 3. Evaluation on ScanNet [6] for indoor relative position
estimation. * indicates models trained on MegaDepth [20].
Pose estimation AUC
@5◦ @10◦ @20◦
28.0
14.5
5.3
43.9
26.9
11.8
51.8
33.8
16.2
30.5
17.9
7.7
48.0
32.0
15.8
50.6
33.6
16.9
52.9
36.6
18.7

D2-Net [9]+NN
SP [8]+OANet [49]
SP [8]+SuperGlue [32]
DRC-Net [19]*
MatchFormer [46]*
LoFTR-OT [35]*
SEM(ours)*

Detector-based

Detector-free

ous state-of-the-art method by a margin of 2.9%, 2.2% and
1.3% under 3, 5, 10 pixels respectively. This shows that
our proposed Structured Feature Extractor can effectively
model the geometric prior of the image content under illu-
mination changes, while Epipolar Attention/Matching can
effectively filter out the effect of irrelevant regions due to
the viewpoint variations.

4.3. Relative Pose Estimation

Dataset and Metric. To evaluate the performance of
our SEM in relative pose estimation, we conduct experi-
ments on two datasets, MegaDepth [20] and ScanNet [6].
MegaDepth [20] is a large-scale outdoor dataset consisting
1 million internet images of 196 different outdoor scenes,
reconstructed by COLMAP [34]. Depth maps as interme-
diate results can be used to obtain ground truth matches.
We follow the same testing pairs and use the same 1500
image pairs as LoFTR [35]. All test images are resized to
1216 in their longer dimension. On the other hand, Scan-
Net [6] is usually used to validate the performance of in-
door pose estimation, which is composed of monocular se-
quences with ground truth poses and depth maps. Wide
baselines and extensive textureless regions in image pairs
make ScanNet benchmark challenging. All test images are
resized to 640 × 480. It is worth noting that we evaluate our
SEM trained on MegaDepth [20] on ScanNet [6]. We report
the AUC of pose error at thresholds (5◦, 10◦, 20◦) in both
benchmark as LoFTR [35]. Our SEM with proposed mod-
ules achieves state-of-the-art performance on both datasets.
Results. As Table 2 illustrated, our SEM show an
outstanding performance on MegaDepth [20] compared to
other methods. Respectively, our method outperformances
the previous best method with 2.7% and 1.4% in AUC@5◦

7

Figure 7. Visual qualitative comparison of MatchFormer [46] and
our SEM on MegaDepth [20] dataset.

and AUC@10◦. This result shows the outstanding perfor-
mance of our method on outdoor scenes. Furthermore, Ta-
ble 3 compares the performance of our proposed SEM with
other state-of-the-art models on ScanNet [6] dataset. Sim-
ilar with MegaDepth [20], our method ranks the first al-
though the model is not trained on ScanNet [6] dataset,
which demonstrates the strong generalization ability of our
proposed SEM. The main challenge of indoor dataset lies
in the widespread presence of textureless and repetitive tex-
ture regions, where structured information is critical. Our
method generalizes well in indoor dataset thanks to the uti-
lization of geometry prior in proposed Structured Feature
Extractor and Epipolar Attention and Matching. In order
to more strongly demonstrate the effectiveness of our pro-
posed SEM, Figure 7 provides a qualitative result compared
with other methods. Our method has an outstanding perfor-
mance on textureless and reppetitive texture regions.

4.4. Visual Localization

Dataset and Metric. To evaluate the performance of
our SEM in visual localization, we use the InLoc [38]
dataset, which consists of 9972 RGBD images. Among
them, 329 RGB images are selected as queries for visual lo-
calization. InLoc [38] presents challenges such as texture-
less regions and repetitive patterns under large viewpoint
changes. We evaluate the performance of our SEM trained
on MegaDepth [20] in the same way as LoFTR [35]. The
metric used in InLoc [38] measures the percentage of im-
ages registered within given error thresholds.

Results. Our method’s performance on the InLoc [38]
benchmark is summarized in Table 4, where it achieves the
best performance on DUC1 and performs comparably to
state-of-the-art methods on DUC2. This demonstrates our

Table 4. Visual localization evaluation on the InLoc [38] bench-
mark.

Table 6. Ablation Study with different s0 in Epipolar Attention on
MegaDepth [20].

Method

LoFTR [35]
MatchFormer [46]
ASpanFormer [5]
SEM(ours)

DUC1

DUC2

(0.25m, 10◦) / (0.5m, 10◦) / (1m, 10◦)
47.5 / 72.2 / 84.8
46.5 / 73.2 / 85.9
51.5 / 73.7 / 86.4
52.0 / 74.2 / 87.4

54.2 / 74.8 / 85.5
55.7 / 71.8 / 81.7
55.0 / 74.0 / 81.7
50.4 / 76.3 / 83.2

Table 5. Ablation Study of each component on MegaDepth [20].
SF indicates Structured Feature extractor, and EAM refers to
Epipolar Attention and Matching.

Index Multi-Level

SF

EAM

1
2
3
4

✓
✓
✓

✓
✓

✓

Pose estimation AUC
@5◦ @10◦ @20◦
75.3
62.2
45.6
76.3
63.1
46.7
76.8
64.3
47.3
77.4
64.7
48.1

Figure 8. Visualization of the epipolar banded areas corresponding
to some points and matching results on MegaDepth [20] and Scan-
Net [6]. Points and corresponding epipolar regions are identified
by the same color.

s0

5
10
15
20

Pose estimation AUC
@5◦ @10◦ @20◦
76.2
62.7
45.6
77.4
64.7
48.1
77.2
64.3
47.5
76.4
62.4
46.7

useful in local matching, which is verfied by the results
of Index-2 and Index-1. Comparing the results of Index-
2 and Index-1, we find that the proposed Structured Fea-
ture Extractor helps during the inference phase, increasing
performance with an improvement of +0.6 AUC@5◦, +1.2
AUC@10◦ and +0.5 AUC@20◦.

Effectiveness of Epipolar Attention. As shown in Ta-
ble 5, We replace the original linear attention and global
matching with our Epipolar Attention and Epipolar Match-
ing in Index-4. Comparing the results of Index-4 and Index-
3, we can see that the performance is improved, which in-
dicates the effectiveness of our proposed Epipolar Atten-
tion and Epipolar Matching. In Figure 8, we visualize the
matching results for several pair of images. Specifically, we
randomly select points in the reference image and identify
their corresponding epipolar band regions (marked by same
color) in the source image. For the points in the source
image, the corresponding area is also found in the refer-
ence image. The attention is computed within these points
and their corresponding band regions. The visualization re-
sults show that our module can effectively utilize the rel-
ative camera poses to filter out irrelevant regions. To fur-
ther explore the effect of eliminating irrelevant regions, we
explored the effect of different s0 on MegaDepth dataset.
As Table 6 shows, an appropriate value for s0 is crucial as
it can balance the filtering of unwanted regions and toler-
ance to camera pose estimation errors. If s0 is too small, it
may lead to the exclusion of correct matches when the ini-
tial camera pose estimation is imprecise. On the other hand,
if s0 is too large, it may not effectively filter out irrelevant
regions. This shows that the modules we designed play the
role we expected.

method’s strong generalization ability in visual localization,
even in challenging indoor scenes.

5. Conclusion

4.5. Ablation Study

To deeply analyze and evaluate the effectiveness of each
component in SEM, we conducted detailed ablation studies
on MegaDepth [20]. Here, we use images with a size of 544
for both training and evaluation. In Table 5, we gradually
added the proposed components to the baseline to analyze
their impact.

Effectiveness of Structured Feature Extractor. Ac-
cording to [5], we learn that the multi-level strategy is

In this paper, we propose a novel Structured Epipolar
Matcher (SEM) for local feature matching utilizing the ge-
ometry priors. To make features more discriminating, we
design a Structured Feature Extractor to complement the
appearance features. To exclude the regions of interfer-
ence as much as possible, we propose Epipolar Attention
and Matching in the iterable coarse matching stage. Exten-
sive experimental results on five benchmarks demonstrate
the effectiveness of the proposed method.

8

References

[1] Vassileios Balntas, Karel Lenc, Andrea Vedaldi, and Krys-
tian Mikolajczyk. Hpatches: A benchmark and evaluation
In Proceed-
of handcrafted and learned local descriptors.
ings of the IEEE Conference on Computer Vision and Pattern
Recognition, pages 5173–5182, 2017. 6

[2] Axel Barroso-Laguna, Edgar Riba, Daniel Ponsa, and Krys-
tian Mikolajczyk. Key. net: Keypoint detection by hand-
crafted and learned cnn filters. In Proceedings of the IEEE
International Conference on Computer Vision, pages 5836–
5844, 2019. 1

[3] Gabriele Berton, Carlo Masone, Valerio Paolicelli, and Bar-
bara Caputo. Viewpoint invariant dense matching for visual
geolocalization. In Proceedings of the IEEE/CVF Interna-
tional Conference on Computer Vision, pages 12169–12178,
2021. 2

[4] Hongkai Chen, Zixin Luo, Jiahui Zhang, Lei Zhou, Xuyang
Bai, Zeyu Hu, Chiew-Lan Tai, and Long Quan. Learning
to match features with seeded graph matching network. In
Proceedings of the IEEE/CVF International Conference on
Computer Vision, pages 6301–6310, 2021. 5, 7

[5] Hongkai Chen, Zixin Luo, Lei Zhou, Yurun Tian, Mingmin
Zhen, Tian Fang, David McKinnon, Yanghai Tsin, and Long
Quan. Aspanformer: Detector-free image matching with
adaptive span transformer. In Computer Vision–ECCV 2022:
17th European Conference, Tel Aviv, Israel, October 23–
27, 2022, Proceedings, Part XXXII, pages 20–36. Springer,
2022. 1, 2, 7, 8

[6] Angela Dai, Angel X Chang, Manolis Savva, Maciej Hal-
ber, Thomas Funkhouser, and Matthias Nießner. Scannet:
Richly-annotated 3d reconstructions of indoor scenes.
In
Proceedings of the IEEE conference on computer vision and
pattern recognition, pages 5828–5839, 2017. 7, 8

[7] Angela Dai, Matthias Nießner, Michael Zollh¨ofer, Shahram
Izadi, and Christian Theobalt. Bundlefusion: Real-time
globally consistent 3d reconstruction using on-the-fly sur-
face reintegration. ACM Transactions on Graphics (ToG),
36(4):1, 2017. 1

[8] Daniel DeTone, Tomasz Malisiewicz, and Andrew Rabi-
novich. Superpoint: Self-supervised interest point detection
and description. In Proceedings of the IEEE Conference on
Computer Vision and Pattern Recognition Workshops, pages
224–236, 2018. 1, 2, 6, 7

[9] Mihai Dusmanu, Ignacio Rocco, Tomas Pajdla, Marc Polle-
feys, Josef Sivic, Akihiko Torii, and Torsten Sattler. D2-net:
A trainable cnn for joint detection and description of local
features. In Proceedings of the IEEE Conference on Com-
puter Vision and Pattern Recognition, 2019. 1, 2, 6, 7
[10] Johan Edstedt, M˚arten Wadenb¨ack, and Michael Felsberg.
Deep kernelized dense geometric matching. arXiv preprint
arXiv:2202.00667, 2022. 1

[11] Hugo Germain, Vincent Lepetit, and Guillaume Bour-
maud. Visual correspondence hallucination. arXiv preprint
arXiv:2106.09711, 2021. 5

wild. In Proceedings of the IEEE Conference on Computer
Vision and Pattern Recognition, pages 3022–3031, 2018. 1

[13] Kaiming He, Xiangyu Zhang, Shaoqing Ren, and Jian Sun.
Deep residual learning for image recognition. In Proceed-
ings of the IEEE Conference on Computer Vision and Pattern
Recognition, pages 770–778, 2016. 6

[14] Berthold KP Horn and Brian G Schunck. Determining opti-

cal flow. Artificial intelligence, 17(1-3):185–203, 1981. 2

[15] Shuaiyi Huang, Qiuyue Wang, Songyang Zhang, Shipeng
Yan, and Xuming He. Dynamic context correspondence net-
In Proceedings of the IEEE
work for semantic alignment.
International Conference on Computer Vision, pages 2010–
2019, 2019. 1

[16] Wei Jiang, Eduard Trulls, Jan Hosang, Andrea Tagliasacchi,
and Kwang Moo Yi. Cotr: Correspondence transformer for
matching across images. In Proceedings of the IEEE/CVF
International Conference on Computer Vision, pages 6207–
6217, 2021. 1, 2, 3, 6

[17] Angelos Katharopoulos, Apoorv Vyas, Nikolaos Pappas, and
Franc¸ois Fleuret. Transformers are rnns: Fast autoregressive
transformers with linear attention. In International Confer-
ence on Machine Learning, pages 5156–5165. PMLR, 2020.
5

[18] Diederik P Kingma and Jimmy Ba. Adam: A method for
arXiv preprint arXiv:1412.6980,

stochastic optimization.
2014. 6

[19] Xinghui Li, Kai Han, Shuda Li, and Victor Prisacariu. Dual-
resolution correspondence networks. Advances in Neural In-
formation Processing Systems, 33, 2020. 1, 2, 6, 7

[20] Zhengqi Li and Noah Snavely. Megadepth: Learning single-
view depth prediction from internet photos. In Proceedings
of the IEEE Conference on Computer Vision and Pattern
Recognition, pages 2041–2050, 2018. 6, 7, 8

[21] Tsung-Yi Lin, Piotr Doll´ar, Ross Girshick, Kaiming He,
Bharath Hariharan, and Serge Belongie. Feature pyramid
networks for object detection. In Proceedings of the IEEE
Conference on Computer Vision and Pattern Recognition,
pages 2117–2125, 2017. 3

[22] David G Lowe. Distinctive image features from scale-
invariant keypoints. International Journal of Computer Vi-
sion, 60(2):91–110, 2004. 2

[23] Bruce D Lucas, Takeo Kanade, et al. An iterative image
registration technique with an application to stereo vision,
volume 81. Vancouver, 1981. 2

[24] Yuki Ono, Eduard Trulls, Pascal Fua, and Kwang Moo Yi.
Lf-net: learning local features from images. In Advances in
Neural Information Processing Systems, pages 6237–6247,
2018. 1

[25] Udit Singh Parihar, Aniket Gujarathi, Kinal Mehta, Satyajit
Tourani, Sourav Garg, Michael Milford, and K Madhava Kr-
ishna. Rord: Rotation-robust descriptors and orthographic
views for local feature matching. In 2021 IEEE/RSJ Interna-
tional Conference on Intelligent Robots and Systems (IROS),
pages 1593–1600. IEEE, 2021. 2

[12] Alexander Grabner, Peter M Roth, and Vincent Lepetit. 3d
pose estimation and 3d model retrieval for objects in the

[26] Adam Paszke, Sam Gross, Francisco Massa, Adam Lerer,
James Bradbury, Gregory Chanan, Trevor Killeen, Zeming

9

Lin, Natalia Gimelshein, Luca Antiga, et al. Pytorch: An im-
perative style, high-performance deep learning library. Ad-
vances in neural information processing systems, 32, 2019.
6

[27] Mikael Persson and Klas Nordberg. Lambda twist: An accu-
rate fast robust perspective three point (p3p) solver. In Pro-
ceedings of the European Conference on Computer Vision,
pages 318–332, 2018. 1

[28] Jerome Revaud, Philippe Weinzaepfel, C´esar Roberto de
Souza, and Martin Humenberger. R2D2: repeatable and re-
liable detector and descriptor. In Advances in Neural Infor-
mation Processing Systems, 2019. 1, 2, 6

[29] Ignacio Rocco, Relja Arandjelovi´c, and Josef Sivic. Efficient
neighbourhood consensus networks via submanifold sparse
In Proceedings of the European Conference
convolutions.
on Computer Vision, pages 605–621, 2020. 1, 6

[30] Ignacio Rocco, Mircea Cimpoi, Relja Arandjelovi´c, Akihiko
Torii, Tomas Pajdla, and Josef Sivic. Neighbourhood consen-
sus networks. In Advances in Neural Information Processing
Systems, pages 1658–1669, 2018. 1, 2

[31] Ethan Rublee, Vincent Rabaud, Kurt Konolige, and Gary
Bradski. Orb: An efficient alternative to sift or surf. In 2011
International conference on computer vision, pages 2564–
2571. Ieee, 2011. 2

[32] Paul-Edouard Sarlin, Daniel DeTone, Tomasz Malisiewicz,
and Andrew Rabinovich.
Superglue: Learning feature
matching with graph neural networks. In Proceedings of the
IEEE Conference on Computer Vision and Pattern Recogni-
tion, pages 4938–4947, 2020. 1, 2, 6, 7

[33] Torsten Sattler, Will Maddern, Carl Toft, Akihiko Torii,
Lars Hammarstrand, Erik Stenborg, Daniel Safari, Masatoshi
Okutomi, Marc Pollefeys, Josef Sivic, et al. Benchmark-
ing 6dof outdoor visual localization in changing conditions.
In Proceedings of the IEEE Conference on Computer Vision
and Pattern Recognition, pages 8601–8610, 2018. 1

[34] Johannes L Schonberger and Jan-Michael Frahm. Structure-
In Proceedings of the IEEE Con-
from-motion revisited.
ference on Computer Vision and Pattern Recognition, pages
4104–4113, 2016. 1, 7

[35] Jiaming Sun, Zehong Shen, Yuang Wang, Hujun Bao, and
Xiaowei Zhou. Loftr: Detector-free local feature matching
In Proceedings of the IEEE/CVF Con-
with transformers.
ference on Computer Vision and Pattern Recognition, pages
8922–8931, 2021. 1, 2, 3, 6, 7, 8

[36] Weiwei Sun, Wei Jiang, Eduard Trulls, Andrea Tagliasacchi,
and Kwang Moo Yi. Acne: Attentive context normalization
for robust permutation-equivariant learning. In Proceedings
of the IEEE/CVF conference on computer vision and pattern
recognition, pages 11286–11295, 2020. 3

[37] Weiwei Sun, Daniel Rebain, Renjie Liao, Vladimir
Tankovich, Soroosh Yazdani, Kwang Moo Yi, and Andrea
Tagliasacchi. Neuralbf: Neural bilateral filtering for top-
In Proceed-
down instance segmentation on point clouds.
ings of the IEEE/CVF Winter Conference on Applications of
Computer Vision, pages 551–560, 2023. 3

[38] Hajime Taira, Masatoshi Okutomi, Torsten Sattler, Mircea
Cimpoi, Marc Pollefeys, Josef Sivic, Tomas Pajdla, and Ak-
Indoor visual localization with dense
ihiko Torii.

Inloc:

In Proceedings of the IEEE
matching and view synthesis.
Conference on Computer Vision and Pattern Recognition,
pages 7199–7209, 2018. 1, 7, 8

[39] Shitao Tang, Jiahui Zhang, Siyu Zhu, and Ping Tan.
Quadtree attention for vision transformers. arXiv preprint
arXiv:2201.02767, 2022. 7

[40] Zachary Teed and Jia Deng. Raft: Recurrent all-pairs field
In Computer Vision–ECCV
transforms for optical flow.
2020: 16th European Conference, Glasgow, UK, August 23–
28, 2020, Proceedings, Part II 16, pages 402–419. Springer,
2020. 3

[41] Carl Toft, Daniyar Turmukhambetov, Torsten Sattler, Fredrik
Kahl, and Gabriel J Brostow. Single-image depth predic-
In Computer Vision–
tion makes feature matching easier.
ECCV 2020: 16th European Conference, Glasgow, UK, Au-
gust 23–28, 2020, Proceedings, Part XVI 16, pages 473–492.
Springer, 2020. 2

[42] Prune Truong, Martin Danelljan, Luc V Gool, and Radu
Timofte. Gocor: Bringing globally optimized correspon-
dence volumes into your neural network. Advances in Neural
Information Processing Systems, 33:14278–14290, 2020. 2
[43] Prune Truong, Martin Danelljan, and Radu Timofte. Glu-
net: Global-local universal network for dense flow and
In Proceedings of the IEEE Conference
correspondences.
on Computer Vision and Pattern Recognition, pages 6258–
6268, 2020. 2, 3

[44] Prune Truong, Martin Danelljan, Radu Timofte, and Luc
Van Gool. Pdc-net+: Enhanced probabilistic dense corre-
spondence network. arXiv preprint arXiv:2109.13912, 2021.
2, 3, 6, 7

[45] Michał Tyszkiewicz, Pascal Fua, and Eduard Trulls. Disk:
Learning local features with policy gradient. Advances in
Neural Information Processing Systems, 33:14254–14265,
2020. 6

[46] Qing Wang, Jiaming Zhang, Kailun Yang, Kunyu Peng, and
Rainer Stiefelhagen. Matchformer: Interleaving attention in
In Proceedings of the
transformers for feature matching.
Asian Conference on Computer Vision, pages 2746–2762,
2022. 1, 2, 7, 8

[47] Kwang Moo Yi, Eduard Trulls, Vincent Lepetit, and Pascal
Fua. Lift: Learned invariant feature transform. In Proceed-
ings of the European Conference on Computer Vision, pages
467–483, 2016. 2

[48] Jiahuan Yu, Jiahao Chang, Jianfeng He, Tianzhu Zhang, and
Feng Wu. Adaptive spot-guided transformer for consistent
local feature matching. arXiv preprint arXiv:2303.16624,
2023. 1, 2, 3

[49] Jiahui Zhang, Dawei Sun, Zixin Luo, Anbang Yao, Lei
Zhou, Tianwei Shen, Yurong Chen, Long Quan, and Hon-
gen Liao. Learning two-view correspondences and geome-
try using order-aware network. In Proceedings of the IEEE
International Conference on Computer Vision, pages 5845–
5854, 2019. 7

[50] Qunjie Zhou, Torsten Sattler,

and Laura Leal-Taixe.
Patch2pix: Epipolar-guided pixel-level correspondences. In
Proceedings of the IEEE/CVF conference on computer vi-
sion and pattern recognition, pages 4669–4678, 2021. 2, 6

10

