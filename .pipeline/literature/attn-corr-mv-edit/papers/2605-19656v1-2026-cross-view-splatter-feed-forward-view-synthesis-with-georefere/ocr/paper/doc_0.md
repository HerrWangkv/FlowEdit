6
2
0
2

y
a
M
9
1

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
5
6
9
1
.
5
0
6
2
:
v
i
X
r
a

Cross-View Splatter: Feed-Forward View Synthesis with Georeferenced Images

Matias Turkulainen1*

Akshay Krishnan2

Filippo Aleotti3

Guillermo Garcia-Hernando3

Juho Kannala1,4

Arno Solin1,5

Mohamed Sayed3

Gabriel Brostow6

Daniyar Turmukhambetov3

1Aalto University

2Georgia Tech

3Niantic Spatial

4University of Oulu

5ELLIS Institute Finland

6UCL

Figure 1. Cross-View Splatter is a feed-forward model that predicts Gaussian splats for GPS-tagged ground level images and corre-
sponding orthorectified satellite imagery from mapping services. It predicts Gaussian splats for both ground level and bird’s-eye views in
a unified coordinate system and supports multiple input images with unknown 6DoF poses. Only the GPS location of the ground level
images is required. Our model improves scene coverage and novel-view synthesis compared to using ground imagery alone.

Abstract

We present Cross-View Splatter, a feed-forward method that
predicts pixel-aligned Gaussian splats for outdoor scenes
captured at ground level AND by satellite. Faithful recon-
structions require good camera coverage, but ground im-
agery is time-consuming and hard to capture at scale for
large outdoor scenes. Fortunately, satellite imagery can
provide a global geometric prior that is easy to access via
public APIs. Cross-View Splatter fuses orthorectified satel-
lite views with GPS-tagged ground photos to predict Gaus-
sian splats in a unified 3D coordinate frame. By aligning
ground and bird’s-eye feature representations, our model
improves scene coverage and novel-view synthesis, com-
pared to ground imagery alone. We train on curated georef-
erenced datasets and paired satellite–terrain data, mined
from open mapping services. We evaluate our method on

*Work done as an intern at Niantic Spatial.

a new benchmark for novel-view synthesis with georefer-
enced imagery allowing comparison to prior state-of-the-
art methods. Our code and data preparation will be avail-
able at https://nianticspatial.github.io/
cross-view-splatter/.

1. Introduction

Advances in 3D perception are transforming how visual
systems model, interpret, and interact with the physical
world. Generalized 3D reconstruction, in particular, has
seen considerable success, with methods like [17, 39, 81,
83, 94, 103] allowing for accurate 3D point reconstruction
using one or more images in a matter of seconds, with little
to no prior information about camera calibrations. In addi-
tion, methods like [7, 36, 91, 95, 103] have extended feed-
forward 3D reconstruction to novel-view synthesis by pre-
dicting Gaussian attributes for pixel-aligned points, which

1

Feed-Forward3DGS…Satellite imageHeightmapConfidencePrevious work+…Cross-View SplatterOursGround images 
 
 
 
 
 
can be rendered via 3D Gaussian splatting [40], a desir-
able downstream task for 3D reconstruction. Despite this
remarkable progress, a fundamental limitation still per-
sists:
these methods are designed, trained, and evaluated
on ground level perspective imagery. This stems from the
fact that widely used 3D foundation model training datasets
consist predominantly of ground level calibrated views with
aligned depth maps [3, 9, 27, 28, 47, 49, 64, 67, 97]. How-
ever, this reliance introduces significant scalability chal-
lenges, as modeling city-scale environments requires vast
amounts of data that are both difficult to capture and com-
putationally costly to process.

In contrast, satellite imagery provides a complementary
perspective for outdoor captures. From a bird’s-eye view
(BEV), large-scale features such as roads and building
footprints are more clearly delineated compared to ground-
level imagery alone. High-quality satellite data is also
readily available: mapping services such as Google Maps
[29], Azure Maps [54], and Esri World Imagery [18]
provide global surface imagery as fast, queryable tiled
web maps (orthorectified satellite imagery). Our core
insight is that, for geo-localized ground-level captures,
tiled web-map satellite imagery provides a strong prior for
global scene structure and geometry beyond street-view
observations. Nonetheless, compared with ground-level
or UAV imagery [14], satellite imagery remains challeng-
ing due to its coarser spatial resolution and variation in
weather, illumination, and season, making it impractical
for conventional structure-from-motion and 3D Gaussian
splatting frameworks.

We therefore leverage satellite imagery in a learned man-
ner to capture low-resolution scene geometry. We intro-
duce Cross-View Splatter, a feed-forward method that uses
both ground-level imagery and orthographic satellite im-
agery from freely available mapping services. Given one or
more ground-level images with GPS and heading metadata,
our model queries a corresponding BEV image. Ground
and satellite images are encoded into a unified feature space
via cross-attention [15] with a strong pre-trained 3D recon-
struction model [36, 81]. This feature space is then used to
regress 3D Gaussian splat attributes. We backproject splats
from ground images using perspective projection and from
satellite images using orthographic projection, then merge
them into a single 3D scene representation for novel-view
rendering.

However, orthoimagery poses a fundamental challenge.
Orthorectification removes perspective effects and paral-
lax, making 3D reconstruction from tiled web map im-
agery alone impossible for classical MVS methods [25, 43,
44, 62]. Sparse overlap between surfaces visible in satel-
lite and ground views also makes feature-based 3D recon-
struction [68] very challenging. To train our feed-forward
method with suitable 3D data for ground and orthoimagery,

we augment existing georeferenced ground-level datasets.
We mine Digital Elevation Models (DEMs) and terrain
data from public geological surveys [22, 54, 77] to create
satellite-height map pairs, which provide a suitable 3D su-
pervisory signal for satellite perspectives.

Contributions.
To summarize, we provide the follow-
ing contributions: (1) a novel feed-forward method capable
of synthesizing Gaussian splats for both ground level per-
spective imagery and orthorectified satellite views, a first of
its kind. We leverage satellite views alongside ground im-
agery to achieve greater coverage and a superior ability to
extrapolate to novel views, an advantage over methods re-
stricted to ground imagery alone. (2) Curated datasets with
ground level imagery with georeferenced BEV satellite im-
ages and terrain height maps; and (3) a new challenging out-
door scenes benchmark of ground level images with aligned
satellite views allowing comparison of state-of-the-art feed-
forward 3D Gaussian splatting methods.

2. Related Work

Feed-forward reconstruction. Feed-forward reconstruc-
tion refers to learning based methods for reconstructing
the geometry of a scene via a single forward pass of a
neural network.
In contrast to classical structure-from-
motion (SfM) [8, 32, 57, 68] and multi-view stereo (MVS)
[24, 30, 66] methods that reconstruct the scene with op-
timization schemes, feed-forward approaches are attrac-
tive for their speed and ability to generalize to challeng-
ing sparse inputs. The seminal work DUSt3R [86] intro-
duced a ViT [15] encoder-decoder with self- and cross-
attention that regresses two-view point maps in a canoni-
cal frame. Follow-up works [17, 39, 51, 52, 74, 81, 94]
extended DUSt3R’s two-view limited architecture to multi-
view reconstruction. Methods like [2, 39, 81, 83, 88] also
regress 6DoF camera poses relative to an arbitrary refer-
ence image, with [79] even using aerial perspective view-
points. However, integrating orthoimagery remains an open
and largely unexplored challenge.

Feed-forward novel-view synthesis.
Learning based
methods for view synthesis have also been proposed.
Early works adopted multi-plane images (MPI) [105] as a
scene representation for small baseline novel-view synthe-
sis. They included single-view methods [76] and multi-
view ones [71, 82, 105], and utilized CNN based architec-
tures for feature extraction and 3D regression. With the ad-
vent of NeRF’s [55], methods like [6, 16, 98] use multi-view
architectures with NeRF-like volume rendering for view-
synthesis.

The success of 3D Gaussian splatting [40] motivated
a series of works, notably [5, 7, 33, 36, 70, 87, 91, 95],
that regress per-pixel Gaussian attributes rendered to novel
views via splatting-based rasterization. Methods such as

2

Figure 2. Method overview: Given geolocalized ground images and a single orthorectified satellite perspective, our model synthesizes 3D
Gaussian splats in a shared coordinate frame. Ground views exchange information with satellite views within bidirectional cross-attention
layers. Gaussians are predicted separately from ground and satellite branches, which are then combined into a unified coordinate frame.
Although public elevation data is leveraged during training, only the satellite image and ground view(s) are necessary for inference.

NoPoSplat [95] and AnySplat [36] use strong pre-trained
3D foundation models [81, 86] as backbones, distilling their
priors for view synthesis. This is a scalable approach, espe-
cially for datasets without ground-truth geometry [50, 105].
However, 3D foundation models are not trained on satel-
lite imagery and therefore struggle in our cross-view setting.
We adopt a hybrid strategy: we use pre-trained foundation
models [36, 81] for ground-level geometry tasks, and fine-
tune additional satellite-specific layers to align satellite and
ground-level features.

Satellite images for 3D reconstruction. Prior work recon-
structs city-scale 3D models from satellite imagery. Tradi-
tional methods [44, 62, 92] use MVS on non-rectified satel-
lite and aerial images to recover geometry and BEV cam-
era models (RPCs). More recent methods [25, 35, 37, 43]
use Gaussian Splatting: SkySplat [35] is a multi-image
feed-forward method for satellite images, Horizon-GS [37]
jointly splats ground and aerial views, and Skyfall-GS [43]
jointly optimizes splats with diffusion-based refinement.
SkyEyes [25] follows a similar setup and reconstructs
meshes from multi-view satellite imagery with surface-
aligned Gaussians [31], refined in ground-level views via
denoising [101]. A key limitation is reliance on multi-view
off-nadir, non-orthorectified imagery, which is hard to ac-
quire and typically unavailable from mapping services such
as Google Maps. To address this, [34, 90] pair orthorecti-
fied satellite imagery with DEMs to predict satellite-aligned
height maps, then convert them to voxel grids for ray-
traced coarse ground-level depth. We also estimate satellite-
aligned height maps at inference time, but unlike methods
that warp this geometry for depth prediction, we directly
render it into ground-level views using Gaussian splatting.

Satellite-to-ground view-synthesis. Generating ground-

level novel views solely from satellite imagery has also been
studied. Shi et al. [69] use relationships between ortho-
graphic views, height maps, and ground panoramas to warp
satellite texture to ground level. Toker et al. [75] synthesize
ground views with an intermediate polar transformation net-
work. Xu et al. [92] reconstruct a scene mesh with MVS,
project it to ground views, and texture it with a diffusion
model. Sat2Density [60, 61] predicts a tri-plane representa-
tion [4] from top-down views that can be volume-rendered
to known camera views, and unlike other methods can use a
single satellite image. Inspired by these single-image meth-
ods, we adopt a Gaussian splat representation for top-down
views that can be rasterized to novel views. Sky handling is
also important: [61] regularizes sky regions in ground-level
views to be opaque, whereas [60] generates sky color with
StyleGAN-2 [38]. As in [61], we treat sky regions as part
of the ground-level reconstruction model and promote sky
Gaussians to be far away and opaque.

Generative satellite-to-ground methods have also been
proposed. SatDreamer360 [99] predicts a tri-plane feature
representation from BEV views, then synthesizes ground
views by denoising a latent diffusion model [65] with ray-
based cross-attention. Sat2GroundScape [93] reconstructs
a mesh from satellite views and textures it with satellite-
guided denoising. Sat2Scene [45] and Sat2Vid [46] instead
synthesize a point cloud from satellite views, then denoise
and texture it with a 3D diffusion model. Streetscapes [13]
generates ground-level depth and semantics from Google
Maps height maps and semantic labels, then uses them to
condition a video diffusion model that generates ground-
level videos of city blocks. In contrast, feed-forward ap-
proaches like ours synthesize only visible regions in ground
and satellite views without hallucinating unobserved areas.

3

Satellite viewAttn𝑓𝑟𝑎𝑚𝑒×N3DoF alignmentt𝑔𝑟𝑜𝑢𝑛𝑑t𝑠𝑎𝑡𝒢𝑔𝑟𝑜𝑢𝑛𝑑Height maph𝑠atConfidence𝐶𝑠atSatellite GS params𝑜𝑗,Σ𝑗,𝜃𝑗Attn𝑔𝑙𝑜𝑏𝑎𝑙𝒢𝑠𝑎𝑡OrthographicbackprojectionDPTDepthHeadCameraHeadDPTGSHead×LAttnmeta(Sec 3.3)Attn(t𝑠𝑎𝑡, t𝑔𝑟𝑜𝑢𝑛𝑑) Attn(t𝑔𝑟𝑜𝑢𝑛𝑑,t𝑠𝑎𝑡) DPTHeightHeadDPTGSHead(Sec 3.4)Ground GS params𝑜𝑗,Σ𝑗,𝜃𝑗Camera params𝑇𝑖,K𝑖Depth map djgroundConfidence𝐶groundGround views3. Model for Cross-View Splatter

3.1. Problem Formulation

i

Goal. Given an input sequence (I ground
)N
i=0 of ground level
georeferenced imagery, we seek to reconstruct a 3D Gaus-
sian splatting model in a feed-forward fashion with the aid
of a single satellite perspective. Georeferenced imagery
refers to images tagged with 3DoF pose information, specif-
ically GPS latitude, longitude, and heading information
(available in most devices with an IMU [1]), which enable
retrieval of a corresponding top-down orthographic view
I sat with a known spatial resolution rsat, with units of pixels
per meter, from satellite mapping services [18, 29, 54].

0

Coordinate conventions. We construct a coordinate frame
where I ground
serves as the reference, with the queried satel-
lite image I sat centered at this location. We consider I ground
0
as the reference frame and express images I ground
relative to
it. I ground
also defines the zero-altitude location. See Fig. 3
0
for more details. We use i ∈ {0, . . . , N −1} to index images
and j ∈ {0, . . . , M − 1} to index per-pixel attributes.

i>0

3.2. Preliminaries

i

i

p2

Images I ground

Geometry transformer. We seek to encode ground level
perspective imagery and orthoimagery into a similar fea-
ture space for 3D reconstruction. For ground level im-
ages, we adopt the VGGT [81] architecture as a feature ex-
∈ RH×W are encoded using DI-
tractor.
NOv2 [56] to extract a sequence of patch tokens timg
∈
Rli×d with d = 1024 being the embedding dimension and
li = H×W
for a patch size of p = 14. A camera token
i ∈ R1×d and four register tokens treg
i ∈ R1×d [12] are
tcam
prepended to each image token sequence. These concate-
nated token sequences tground
) are pro-
cessed by a N -layer alternating-attention ViT transformer
[15]. Each layer applies the attention mechanism to either
its own image token sequence, referred to as frame attention
Attnframe(ti, ti), or jointly with all image tokens referred
(cid:1). Tokens
to as global attention Attnglobal
tground
are trained to regress 6DoF relative camera poses and
i
intrinsics via the camera tokens tcam
and dense depth and
point maps with DPT [63] heads.

i=0, {ti}N

(cid:0){ti}N

= (tcam

, timg
i

, treg
i

i=0

i

i

i

Gaussian splatting. We express our 3D scene represen-
tation as a set G = {(µj, Σj, oj, θj)}j of Gaussian dis-
tributions (µj, Σj), with opacities oj and view-dependent
colors θj ∈ CNsh represented via order Nsh = 1 spher-
ical harmonics. We regress Gaussian parameters for both
ground and satellite views, represented by Gground and Gsat
respectively. To render Gaussian splats we follow [40] and
use depth-sorted alpha-blending of colors based on accumu-
lated transmittance at each pixel location.

4

Gaussians, G

zw

xw

zc

yw

zc

xc

I sat

xc
I ground
0

yc

Figure 3. Coordinate conventions. We consider camera I ground
to
define the origin of the world coordinates, i.e. the identity pose,
as well as the spatial location of the BEV satellite image I sat.
The BEV I sat frame is aligned with the heading of I ground
such
that the camera look-at direction zc is pointing up in the satellite
view. Gaussian splats G are projected via perspective projection to
ground views, and orthographic projection into BEV views. Other
ground level images I ground

are expressed relative to I ground

0

0

.

i>0

0

3.3. Joint Ground and Satellite Aware Transformer

The direct use of VGGT for orthorectified imagery is prob-
lematic: projections are not perspective, so they lack 6DoF
poses and camera intrinsics and, more fundamentally, depth
estimation is not usable without altitude information. In-
stead, we consider the transformation between ground and
satellite views as 3DoF. We assume this transformation is
known such that alignment as described in Fig. 3 holds.
Similarly, we assume that the reference image I ground
de-
fines the zero-altitude location. We thus formulate BEV ge-
ometry prediction as a height-map regression problem and
estimating heights relative to the I ground

frame.

0

0

To achieve joint predictions with ground and satellite im-
agery, we inject cross-attention layers into the alternating-
attention backbone of [81]. Specifically, we encode a BEV
×d
image I sat ∈ RHsat×Wsat as patch tokens tsat ∈ R
and introduce a bidirectional attention mechanism between
ground tokens tground
and tsat, referred to as Attnmeta. This
consists of two residual cross-attention layers that mix sig-
nals from satellite tokens tsat and ground tokens tground, so

Hsat×Wsat
p2

i

Attnmeta(tsat, tground) = A2(tsat, A1(tground, tsat, tsat)), (1)

where A(Q, K, V ) is the multi-head attention mechanism
[15, 78]. Attnmeta is performed L = 12 times.

3.4. Geometry and Gaussian Splats Prediction

Ground views. Ground tokens tground
flow through N-
layers of alternating Attnframe and Attnglobal attention as
well as L-layers of Attnmeta. Tokens tground
are used to pre-
dict ground level depth maps and confidences with a DPT
head:

i

i

dground
j

, C ground
j

= DPTdepth(tground

i

).

(2)

Input Imgs

Input Sat

hsat

Csat

Gground

Gcombined

]
3
5
[

s
i
l
o
p
o
r
t
e

M

]
2
4
[
T
&
T

Figure 4. Example reconstruction outputs on scenes not seen during training. Left to right: input ground images, input satellite image,
predicted height map, predicted height confidence (black: low, red: high), predicted ground Gaussians, predicted combined Gaussians.

i

j

= backproject(dground

Additionally, a camera-head is used to regress the 6DoF
relative pose Ti and perspective camera intrinsics Ki for
each input ground image using the camera tokens tcam
,
which are used to define the means of ground Gaussians
, ˆKj, ˆTj). The remaining
µground
j
ground Gaussian parameters are predicted with a DPT head
Σground
) that also has a
j
skip connection from the input images to allow color infor-
mation to propagate to the outputs [36].
Satellite views. Satellite tokens tsat are used to regress a
height map relative to I ground
and per-pixel confidence val-
ues C sat, the latter of which is crucial for mitigating the im-
pact of inaccurate or noisy ground-truth terrain height data:

= DPT3DGS(tground

, θground
j

, oground
j

0

i

hsat, C sat = DPTheight(tsat).

(3)

Height map hsat is transformed into 3D Gaussian locations
µsat
j utilizing the known spatial resolution rsat of the satellite
image, so

j = (cid:0)µx µy µz
µsat

(cid:1)⊤

= (cid:0) u
rsat

v
rsat

hsat(u, v)(cid:1)⊤

, (4)

where u, v are pixel locations in I sat. This conversion di-
rectly assumes an orthographic projection model for the
satellite image. Similarly, the remaining satellite Gaussian
Gsat attributes are regressed with a DPT head.

Scene scale normalization. We adopt the per-batch ℓ2-
scaling of the scene derived from backprojected depths, as
established in [81, 86], to normalize depths, poses of ground
imagery, and we also integrate hsat and rsat into the normal-
ization scheme. See the Supplemental for further details.
Notably, at inference time, all network predictions are ex-
pressed in the same normalized coordinate frame.

3.5. Losses

are regularized implicitly via depths dground

µground
j
confidence weighted depth loss

j

with a

Ldepth =

M
(cid:88)

j=1

(cid:16)(cid:13)
ˆdground
(cid:13)
(cid:13)
j

− dground
j

(cid:13)
(cid:13)
(cid:13)2

− α log Cj

(cid:17)

.

(5)

During training, we utilize ground truth camera parameters,
whereas at inference time we utilize predicted parameters.
Camera poses and intrinsics are regularized with an L1 loss:
Lcam = ∥ ˆT − T ∥1 + ∥ ˆK − K∥1. Σj, i.e. the Gaussian
sizes, are regularized with a depth consistency loss between
predicted depths dground

and Gaussian rendered depths, so

j

Lconst =

M
(cid:88)

i=1

(cid:16)(cid:13)
(cid:13)dground
(cid:13)

j

− ˆDground
j,3DGS

(cid:17)

(cid:13)
(cid:13)
(cid:13)

.

(6)

The Gaussian splat colors θground
are
j
regularized with a mean-squared error and perceptual er-
ror [102] between ground-truth input images and Gaussian
splats rendered from input image views, so this loss is

and opacities oground

j

Lground

RGB =

N
(cid:88)

(cid:16)

i=1

∥Ii − C ground

(cid:17)
i,3DGS∥ + γ · LPIPS(Ii, C ground
i,3DGS)

.

(7)

Satellite views.
In a similar fashion, we regularize height
predictions hsat with a confidence weighted loss: Lheight =
ˆhsat − hsat(cid:13)
(cid:13)
(cid:13)
(cid:13)
− α log C sat. Differently from ground views,
(cid:13)2
(cid:13)
for color supervision, we render satellite Gaussians to both
input views as well as novel views, so

Lsat

RGB =

N
(cid:88)

i=1

∥Ii −C sat

i,3DGS∥+

K
(cid:88)

k=1

(∥Ik,nvs −C sat

k,3DGS∥), (8)

Ground views. We supervise our ground Gaussians
Gground = {(µj, Σj, oj, θj)}j with the following losses.

where Invs are selected as interpolating views between the
bounds of the input images N .

5

Combined ground and BEV views. Lastly, we promote
the synergy between the two Gaussian sets Gground and Gsat
by computing a loss on Gcombined = Gground ∪ Gsat, namely

Lcombined
RGB

=

N
(cid:88)

i=1

∥Ii − C combined

i,3DGS ∥.

(9)

BEV rendering.
In Eq. (7) and Eq. (8), we regularize
Gground and Gsat with ground level views. To introduce a
similar BEV constraint, we reproject Gaussian splats via
orthographic projection onto the satellite plane. A key dif-
ference lies in the Gaussian size Σj: while perspective
Gaussian splatting scales Σj proportionally to the inverse z-
depth (distance between camera Ti and Gaussian mean µj),
orthographic projection omits this depth-dependent scaling.
Therefore, when transforming Gground and Gsat into the BEV
perspective, we directly project normalized world coordi-
nates into satellite pixel space using the spatial resolution
rsat factor of the satellite image. We compute a combined
Gaussian rendering loss in the satellite view, so

LBEV = ∥I sat − C combined

3DGS

∥,

(10)

3DGS

denotes renders from combined Gaussians

where C combined
Gcombined = Gground ∪ Gsat.
Sky regularization. Sky pixels lack reliable depth cues
and often produce erroneous depth estimates. To handle
such regions, we identify sky pixels using an off-the-shelf
segmentation model [48, 80, 107] and penalize implausibly
close depth estimates using

Lsky depth =

M
(cid:88)

j=0

Mj · ReLU(τ − dground

j

),

(11)

where τ is a threshold distance and

Mj =

(cid:40)

1
0

if sky
otherwise.

We also observe that explicitly promoting opaqueness of the
sky pixels is necessary, so

Lsky alpha =

M
(cid:88)

j=0

Mj · ∥1 − oj∥1.

(12)

We denote the total sky loss with Lsky = Lsky depth +
Lsky alpha.

3.6. Georeferenced Data Curation

To train our model, we collected a set of geolocalizable
ground level datasets, then augment those with BEV satel-
lite images and terrain height data. For orthoimages, we
use tiled web map providers Google Maps [29], Azure

6

Satellite

Height Map

Ground Image

]
3
5
[

s
i
l
o
p
o
r
t
e

M

]
6
0
1
[

R
O
G
I
V

Figure 5.
mented data. Ground 3DoF pose is denoted with green ↑ arrow.

Illustration of training samples from our BEV aug-

Table 1. Our training data consists of georeferenced outdoor im-
ages that include 3DoF pose information, satellite imagery, ter-
rain height maps, and/or ground level depth data. Our driving
scenes are sourced from Metropolis and VIGOR. VIGOR contains
panoramas, we create perspective cutouts with 90◦ FoV. * we gen-
erate pseudo-ground truth depths using UniK3D [59].

Name

Satellite Terrain Maps Depth Maps # scenes Static scenes?

Metropolis [53]
VIGOR [106]
MapFree [1]
VKITTI2 [3, 23]
DL3DV[49]

✓
✓
-
-
-

✓
✓
-
-
-

✓
*
✓
✓
✓

75
52K
655
21
10K

-
✓
✓
-
✓

Maps [54], and Esri World Imagery [18]. For access, we
used [19–21] and query views at ground level GPS loca-
tions at a sampling density of 2 pixels per meter, at reso-
lution 512×512. For terrain data, we leverage government
and public lidar data, namely Geological Survey data [77]
and various data from [22]. We illustrate training samples
in Fig. 5 and give a breakdown of datasets in Table 1. We
give more examples and details in the Supplemental. Due
to licensing restrictions (e.g. Google Maps, Azure Maps) we
host only our additional data, and will provide code to query
for the satellite images and reproduce the training datasets.

4. Experiments

We evaluate Cross-View Splatter on novel view synthesis.

Datasets. We introduce a new task: view synthesis with
geolocalized outdoor images. Because no benchmark cur-
rently exists for this setting, we construct one by augment-
ing the well known Tanks and Temples dataset [42] and se-
lected outdoor scenes from the DL3DV-Benchmark [49].
Specifically, we manually align and scale the COLMAP
[68] reconstructions of 10 outdoor scenes from Tanks and
Temples and 40 scenes from DL3DV to satellite imagery.
This alignment process is detailed in the Supplemental.
We then evaluate our method and competing baselines in
a sparse view setting with varying numbers of input views.

Training Data. We train with a combination of ground-

Table 2. Outdoor Tanks and Temples sparse-view synthesis. Metrics are averaged over 10 scenes. For Cross-View Splatter, we report
ground-only, terrain-only, and combined (ground+terrain) reconstructions. Methods marked with * use ground-truth intrinsics. Methods
marked with * require multi-view input and were given one additional adjacent frame during testing. Sat2Density† takes a single satellite
image stylized with one context image (see Fig. 6).

Method

Splatfacto

MVSplat
DepthSplat
NoPoSplat
Long-LRM
AnySplat

Sat2Density†

Ours

Method

Splatfacto

MVSplat
DepthSplat
NoPoSplat
Long-LRM
AnySplat

Ours

GT Pose?

PSNR↑

1 context view
SSIM↑

✓

✓
✓
*
-
-

✓

-
-
-

-

-
-
6.43*
8.53
7.48

8.81

11.13
8.92
8.39

-

-
-
0.1062*
0.3392
0.3572

0.3557

0.3764
0.3621
0.3783

LPIPS↓

-

-
-
0.7040*
0.7054
0.6482

0.8172

0.6286
0.6066
0.6257

PSNR↑

11.53

6.93
9.61
8.97
8.53
9.85

8.90

11.67
9.94
9.82

2 context views
SSIM↑

LPIPS↓

PSNR↑

3 context views
SSIM↑

0.2611

0.1252
0.3146
0.2197
0.3392
0.3483

0.3507

0.3725
0.3615
0.4341

0.6436

0.6997
0.6077
0.6830
0.7054
0.5773

0.8097

0.5984
0.5877
0.7474

11.72

7.58
10.72
8.82
10.54
10.93

8.85

12.00
10.61
9.63

0.2888

0.1631
0.3557
0.2359
0.3253
0.3775

0.3508

0.3855
0.3763
0.4301

LPIPS↓

0.6267

0.6941
0.5873
0.6825
0.6477
0.5331

0.8037

0.5699
0.5631
0.7472

Combined
Ground
Terrain

Table 3. Outdoor DL3DV sparse-view synthesis results. Results are averaged over 40 scenes.

GT Pose?

PSNR↑

1 context view
SSIM↑

LPIPS↓

PSNR↑

2 context views
SSIM↑

LPIPS↓

PSNR↑

3 context views
SSIM↑

✓

✓
✓
*
-
-

-
-
-

-

-
-
6.89*
4.78
8.37

11.33
9.00
8.24

-

-

-
-
0.0669*
0.3153
0.2639

0.2741
0.2592
0.2790

-
-
0.7019*
0.7196
0.6498

0.6307
0.6191
0.6884

13.46

6.27
8.58
11.01
9.74
10.37

12.10
10.05
8.41

0.2962

0.0413
0.1569
0.2670
0.2842
0.3014

0.2976
0.2878
0.2801

0.6158

0.7174
0.6774
0.6665
0.6813
0.5702

0.5940
0.5842
0.6932

13.61

6.29
9.04
11.10
10.93
10.88

12.61
10.65
8.30

0.3018

0.0474
0.1817
0.2731
0.2890
0.3122

0.3204
0.3103
0.2834

LPIPS↓

0.6026

0.7158
0.6761
0.6687
0.6149
0.5557

0.5683
0.5606
0.6928

Combined
Ground
Terrain

GT image

RGB (terrain)

Depth

BEV Depth

Satellite

s
r
u
O

]
1
6
[

y
t
i
s
n
e
D
2
t
a
S

Figure 6. Satellite-to-ground qualitative results. Column 1: tar-
get ground image and satellite image input. Columns (2-4): Pre-
dictions. (Top) our Gsat rendered to ground-view RGB, ground-
view depth, and BEV depth. (Bottom) Sat2Density [61] with RGB
and volume-rendered ground/BEV depths from predicted density.
Our method produces sharper, more accurate depth maps. The
scene is challenging for Sat2Density [61], as it was predominantly
trained on US country-side images.

view only datasets and those that we augment with satellite
imagery, see Table 1 and Sec 3.6. Note that for DL3DV[49],
we remove benchmark scenes from our training data.
Baselines. We consider various feed-forward novel-view
methods. We compare against a) MVSplat [7] and b) Depth-
Splat [91] for cost-volume based multi-view 3DGS meth-
ods c) AnySplat [36], a feed-forward method initialized
by the [81] model weights, d) NoPoSplat [95], a similar

7

feed-forward method initialized by [86] weights, and the
e) Splatfacto [73] method, our baseline that performs per-
scene optimization using input views taking 5+ minutes
to optimize each scene. We also provide qualitative re-
sults comparing satellite-to-ground-only view-synthesis us-
ing Sat2Density [61].

As DL3DV-10K includes DL3DV-Benchmark scenes
and NoPoSplat trains on the entire set, in Table 3 we eval-
uate the RealEstate10K [105] variant of NoPoSplat. We do
not compare against FLARE [103], as their training data
contains scenes of DL3DV-Benchmark and scenes of Tanks
and Temples within the Megadepth dataset. For fairness, we
center-crop input and target images to square images and
rescale to each method’s training resolution.

View Selection. First, we compute frame overlaps based on
the number of co-visible sparse points recovered by Colmap
across every view pair. For context views, we start by se-
lecting the first index in each scene and then we select each
subsequent required context view by optimizing for a target
overlap. For each combination of context views, we select
four target views, each at varying overlap targets to the con-
text views. See the Supplemental for more details.

Evaluation metrics. We report PSNR, SSIM [89], and
LPIPS (VGG-net) [102] metrics. For our method, we re-
port metrics for ground level Gaussians (ground), satellite-
to-ground level Gaussians (terrain), and combined ground
and satellite Gaussians (combined (Ours)).

Figure 7. Qualitative results. We show results for a target image from the Outdoor Tanks and Temples dataset under the sparse-view
synthesis setting. Our method extrapolates into unobserved regions by leveraging visual cues from the corresponding satellite image.

↑
R
N
S
P

14

12

10

8

6

Baseline

w/ Lconst

w/ Lsky

Input Image 1

AnySplat
Combined
(Ours)

w/ sat

w/ all losses

GT Image

Input Image 2

0

0.1

0.4
0.3
0.2
IoU (Context vs. Target)

0.5

Figure 8. Stratified evaluation. Bucketed PSNR performance
(5% bins) vs. image overlap on our geolocalized Tanks & Temples
dataset.

Implementation details. We use PyTorch [58] with
gsplat (v1.5) [96] for Gaussian rasterization. We ini-
tialize our model from AnySplat [36]. We train for 4
days on 2×-A100 GPUs with a batch size of 10, using
FlashAttention-v2 [10, 11] and mixed-precision. We resize
satellite images and terrain heights such that their spatial
extent is 244 meters. Our input resolution is 518×518.

4.1. Results and Ablations

We report novel view synthesis results in Tables 2 and 3.
Our method matches or outperforms baselines, with the
satellite head (Combined) improving scores across all con-
text coverage levels. Although overall PSNR values are low,
this reflects the challenging setup—input–target pairs have
low overlap (IoU ≈ 0.05–0.5), making many cases diffi-
cult. Cost-volume baselines like MVSplat and DepthSplat
require multiple inputs and tend to fail under 1-view or
small-baseline conditions, where our satellite-conditioned
model performs more robustly. Qualitative comparisons are
shown in Fig. 7 and Fig. 6.

In Fig. 8, we stratify Tanks and Temples by context–
target IoU (co-visible COLMAP features at 5% bins) and
plot PSNR. The satellite model outperforms the base-
line across bins, with the largest gains at low overlap (≤
0.15 IoU), indicating stronger extrapolation to novel views.
Ablations in Tab. 4 and Fig. 9 show that consistency and sky
regularization improve VGGT w/ 3DGS, while VGGT w/
3DGS w/ SAT performs best, especially with Lsat
RGB, likely
due to better BEV coverage of occluded and unseen regions.

Figure 9. Qualitative ablation of model with 2 input images.

Table 4. Quantitative ablation on the Metropolis dataset. Metrics
are averaged over 36 test scenes, covering 2 input and 2 interpo-
lated novel-views. Our satellite variant achieves superior results
due to its larger BEV coverage, allowing for extrapolation into oc-
cluded and unseen regions in large baseline driving scenes.

Method

VGGT w/ 3DGS:

Lcam + Ldepth + Lground
RGB
+Lconst
+Lsky

VGGT w/ 3DGS w/ SAT:

Lcam + Ldepth + Lconst + Lsky + Lcombined
+Lground
RGB
+Lsat

RGB

RGB

Ground Terrain Combined
PSNR

PSNR

PSNR

15.26
16.99
17.10

16.99
16.61
17.59

-
-
-

-
-
-

5.24
5.36
12.25

17.17
16.87
18.63

5. Conclusions

We introduced Cross-View Splatter, a novel feed-forward
method that predicts Gaussian splats for ground and satel-
lite images. Unlike previous approaches, our BEV Gaus-
sians increase scene coverage and improves view-synthesis
in difficult outdoor scenes. To train our model with the
new cross-view setting, we curated a collection of exist-
ing datasets and supplemented them with satellite views and
height maps. We also introduce a new benchmark for novel-
view synthesis with the aid of satellite images using public
outdoor scenes of Tanks and Temples and DL3DV.

6. Acknowledgments

We thank Zawar Qureshi and Jakub Powierza for compute
infrastructure support and Alan Paul for help in generating
terrain data. MT, JK, and AS acknowledge funding from
the Research Council of Finland (362408, 339730).

8

References

[1] Eduardo Arnold, Jamie Wynn, Sara Vicente, Guillermo
´Aron Monszpart, Victor Adrian
Garcia-Hernando,
Prisacariu, Daniyar Turmukhambetov, and Eric Brach-
mann. Map-free visual relocalization: Metric pose relative
to a single image. In ECCV, 2022. 4, 6

[2] Eric Brachmann, Jamie Wynn, Shuai Chen, Tommaso Cav-
´Aron Monszpart, Daniyar Turmukhambetov, and
allari,
Victor Adrian Prisacariu. Scene coordinate reconstruction:
Posing of image collections via incremental learning of a
relocalizer. In ECCV, 2024. 2

[3] Yohann Cabon, Naila Murray, and Martin Humenberger.
Virtual kitti 2. arXiv preprint arXiv:2001.10773, 2020. 2,
6

[4] Eric R Chan, Connor Z Lin, Matthew A Chan, Koki
Nagano, Boxiao Pan, Shalini De Mello, Orazio Gallo,
Leonidas J Guibas, Jonathan Tremblay, Sameh Khamis,
et al. Efficient geometry-aware 3d generative adversarial
networks. In CVPR, 2022. 3

[5] David Charatan, Sizhe Li, Andrea Tagliasacchi, and Vin-
cent Sitzmann. pixelsplat: 3d gaussian splats from image
pairs for scalable generalizable 3d reconstruction. In CVPR,
2024. 2

[6] Anpei Chen, Zexiang Xu, Fuqiang Zhao, Xiaoshuai Zhang,
Fanbo Xiang, Jingyi Yu, and Hao Su. Mvsnerf: Fast
generalizable radiance field reconstruction from multi-view
stereo. arXiv preprint arXiv:2103.15595, 2021. 2

[7] Yuedong Chen, Haofei Xu, Chuanxia Zheng, Bohan
Zhuang, Marc Pollefeys, Andreas Geiger, Tat-Jen Cham,
and Jianfei Cai. Mvsplat: Efficient 3d gaussian splatting
from sparse multi-view images. In ECCV, 2024. 1, 2, 7
[8] David J. Crandall, Andrew Owens, Noah Snavely, and
Sfm with mrfs: Discrete-
Daniel P. Huttenlocher.
continuous optimization for large-scale structure from mo-
tion. PAMI, 2013. 2

[9] Angela Dai, Angel X. Chang, Manolis Savva, Maciej Hal-
ber, Thomas Funkhouser, and Matthias Nießner. Scannet:
In
Richly-annotated 3d reconstructions of indoor scenes.
CVPR, 2017. 2

[10] Tri Dao. FlashAttention-2: Faster attention with better par-

allelism and work partitioning. In ICLR, 2024. 8

[11] Tri Dao, Daniel Y. Fu, Stefano Ermon, Atri Rudra, and
Christopher R´e. FlashAttention: Fast and memory-efficient
exact attention with IO-awareness. In NeurIPS, 2022. 8
[12] Timoth´ee Darcet, Maxime Oquab, Julien Mairal, and Pi-
otr Bojanowski. Vision transformers need registers. arXiv
preprint arXiv:2309.16588, 2023. 4

[13] Boyang Deng, Richard Tucker, Zhengqi Li, Leonidas
Guibas, Noah
and Gordon Wetzstein.
Streetscapes: Large-scale consistent street view generation
using autoregressive video diffusion. In SIGGRAPH, 2024.
3

Snavely,

[14] Oussema Dhaouadi, Riccardo Marin, Johannes Michael
Meier, Jacques Kaiser, and Daniel Cremers. Ortholoc: UAV
6-dof localization and calibration using orthographic geo-
In NeurIPS Datasets and Benchmarks Track, 2025.
data.
2

[15] Alexey Dosovitskiy, Lucas Beyer, Alexander Kolesnikov,
Dirk Weissenborn, Xiaohua Zhai, Thomas Unterthiner,

Mostafa Dehghani, Matthias Minderer, Georg Heigold,
Sylvain Gelly, Jakob Uszkoreit, and Neil Houlsby. An Im-
age is Worth 16x16 Words: Transformers for Image Recog-
nition at Scale. In ICLR, 2021. 2, 4

[16] Yilun Du, Cameron Smith, Ayush Tewari, and Vincent Sitz-
mann. Learning to render novel views from wide-baseline
stereo pairs. CVPR, 2023. 2

[17] Bardienus Pieter Duisterhof, Lojze Zust, Philippe Weinza-
epfel, Vincent Leroy, Yohann Cabon, and Jerome Revaud.
MASt3r-sfm: a fully-integrated solution for unconstrained
structure-from-motion. In 3DV, 2025. 1, 2, 13

[18] Esri.

Esri World Imagery.

https : / / www .
arcgis . com / home / item . html ? id =
10df2279f9684e4a9f6a7f08febac2a9.
Ac-
cessed: 2025-10-05. 2, 4, 6

[19] Florian Fervers. Tiled Web Maps. https://github.
com/fferflo/tiledwebmaps. Accessed: 2025-10-
04. 6

[20] Florian Fervers, Sebastian Bullinger, Christoph Bo-
densteiner, Michael Arens, and Rainer Stiefelhagen.
Uncertainty-aware vision-based metric cross-view geolo-
calization. In CVPR, 2023.

[21] Florian Fervers, Sebastian Bullinger, Christoph Boden-
steiner, Michael Arens, and Rainer Stiefelhagen. Statewide
visual geolocalization in the wild. In ECCV, 2024. 6

[22] Flai.

Collection of open nation-scale lidar datasets.
https : / / registry . opendata . aws / open -
lidar-data. Accessed: 2025-10-19. 2, 6

[23] Adrien Gaidon, Qiao Wang, Yohann Cabon, and Eleonora
Vig. Virtual worlds as proxy for multi-object tracking anal-
ysis. In CVPR, 2016. 6

[24] Silvano Galliani, Katrin Lasinger, and Konrad Schindler.
Massively parallel multiview stereopsis by surface normal
diffusion. In ICCV, 2015. 2

[25] Zhiyuan Gao, Wenbin Teng, Gonglin Chen, Jinsen Wu,
Ningli Xu, Rongjun Qin, Andrew Feng, and Yajie Zhao.
Skyeyes: Ground roaming using aerial view images. arXiv
preprint arXiv:2409.16685, 2024. 2, 3

[26] GDAL Developers. Gdal: Geospatial data abstraction li-

brary. https://gdal.org, 2024. 16

[27] Andreas Geiger, Philip Lenz, Christoph Stiller, and Raquel
IJRR,
Urtasun. Vision meets robotics: The kitti dataset.
2013. 2

[28] Andreas Geiger, Philip Lenz, and Raquel Urtasun. Are we
ready for Autonomous Driving? The KITTI Vision Bench-
mark Suite. In CVPR, 2012. 2

[29] Google.

Google Maps Platform Documentation.
https : / / developers . google . com / maps /
documentation. Accessed: 2025-10-04. 2, 4, 6
[30] Xiaodong Gu, Zhiwen Fan, Siyu Zhu, Zuozhuo Dai,
Feitong Tan, and Ping Tan. Cascade cost volume for high-
resolution multi-view stereo and stereo matching. In CVPR,
2020. 2

[31] Antoine Gu´edon and Vincent Lepetit. Sugar: Surface-
aligned gaussian splatting for efficient 3d mesh reconstruc-
tion and high-quality mesh rendering. CVPR, 2024. 3
[32] Richard Hartley and Andrew Zisserman. Multiple View Ge-
ometry in Computer Vision. Cambridge University Press,
2004. 2

[33] Sunghwan Hong, Jaewoo Jung, Heeseong Shin, Jisang

9

Han, Jiaolong Yang, Chong Luo, and Seungryong Kim.
Pf3plat: Pose-free feed-forward 3d gaussian splatting.
arXiv preprint arXiv:2410.22128, 2024. 2

[34] Xiaomou Hou, Wanshui Gan, and Naoto Yokoya. En-
hancing monocular height estimation from aerial images
with street-view images. arXiv preprint arXiv:2311.02121,
2023. 3

[35] Xuejun Huang, Xinyi Liu, Yi Wan, Zhi Zheng, Bin
Zhang, Mingtao Xiong, Yingying Pei, and Yongjun
Zhang.
Skysplat: Generalizable 3d gaussian splatting
from multi-temporal sparse satellite images. arXiv preprint
arXiv:2508.09479, 2025. 3

[36] Lihan Jiang, Yucheng Mao, Linning Xu, Tao Lu, Kerui
Ren, Yichen Jin, Xudong Xu, Mulin Yu, Jiangmiao Pang,
Feng Zhao, et al. Anysplat: Feed-forward 3d gaus-
sian splatting from unconstrained views. arXiv preprint
arXiv:2505.23716, 2025. 1, 2, 3, 5, 7, 8, 13, 16

[37] Lihan Jiang, Kerui Ren, Mulin Yu, Linning Xu, Junt-
ing Dong, Tao Lu, Feng Zhao, Dahua Lin, and Bo Dai.
Horizon-gs: Unified 3d gaussian splatting for large-scale
aerial-to-ground scenes. In CVPR, 2025. 3

[38] Tero Karras, Samuli Laine, Miika Aittala, Janne Hellsten,
Jaakko Lehtinen, and Timo Aila. Analyzing and improving
the image quality of StyleGAN. In CVPR, 2020. 3

[39] Nikhil Keetha, Norman M¨uller, Johannes Sch¨onberger,
Lorenzo Porzi, Yuchen Zhang, Tobias Fischer, Arno
Knapitsch, Duncan Zauss, Ethan Weber, Nelson Antunes,
Jonathon Luiten, Manuel Lopez-Antequera, Samuel Rota
Bul`o, Christian Richardt, Deva Ramanan, Sebastian
Scherer, and Peter Kontschieder. MapAnything: Univer-
sal feed-forward metric 3D reconstruction. arXiv preprint
arXiv:2509.13414, 2025. 1, 2

[40] Bernhard Kerbl, Georgios Kopanas, Thomas Leimk¨uhler,
and George Drettakis. 3d gaussian splatting for real-time
radiance field rendering. TOG, 2023. 2, 4

[41] Diederik P. Kingma and Jimmy Ba. Adam: A method
International Conference on

for stochastic optimization.
Learning Representations (ICLR), 2015. 13

[42] Arno Knapitsch, Jaesik Park, Qian-Yi Zhou, and Vladlen
Koltun. Tanks and temples: Benchmarking large-scale
scene reconstruction. TOG, 2017. 5, 6, 17

[43] Jie-Ying Lee, Yi-Ruei Liu, Shr-Ruei Tsai, Wei-Cheng
Chang, Chung-Ho Wu, Jiewen Chan, Zhenjun Zhao,
Chieh Hubert Lin, and Yu-Lun Liu. Skyfall-gs: Synthe-
sizing immersive 3d urban scenes from satellite imagery.
arXiv preprint arXiv:2510.15869, 2025. 2, 3

[44] Matthew J. Leotta, Cheng Long, Bastien Jacquet, Michael
Zins, Daniel Lipsa, Jizhe Shan, Boyan Xu, Zhaoyu Li, Xun
Zhang, Shih-Fu Chang, Misu Purri, Jia Xue, and Kristin
Dana. Urban Semantic 3D Reconstruction from Multiview
Satellite Imagery. In CVPRW, 2019. 2, 3

[45] Zuoyue Li, Zhenqiang Li, Zhaopeng Cui, Marc Pollefeys,
and Martin R. Oswald. Sat2Scene: 3D urban scene gener-
ation from satellite images with diffusion. In CVPR, 2024.
3

[46] Zuoyue Li, Zhenqiang Li, Zhaopeng Cui, Rongjun Qin,
Marc Pollefeys, and Martin R. Oswald. Sat2Vid: Street-
view panoramic video synthesis from a single satellite im-
age. In ICCV, 2021. 3

[47] Zhengqi Li and Noah Snavely. Megadepth: Learning
single-view depth prediction from internet photos.
In
CVPR, 2018. 2, 17

[48] Orly Liba, Longqi Cai, Yun-Ta Tsai, Elad Eban, Yair
Movshovitz-Attias, Yael Pritch, Huizhong Chen, and
Jonathan T Barron. Sky optimization: Semantically aware
image processing of skies in low-light photography.
In
CVPRW, 2020. 6

[49] Lu Ling, Yichen Sheng, Zhi Tu, Wentian Zhao, Cheng Xin,
Kun Wan, Lantao Yu, Qianyu Guo, Zixun Yu, Yawen Lu,
et al. Dl3dv-10k: A large-scale scene dataset for deep
learning-based 3d vision. In CVPR, 2024. 2, 6, 7, 16
[50] Andrew Liu, Richard Tucker, Varun Jampani, Ameesh
Makadia, Noah Snavely, and Angjoo Kanazawa.
Infinite
nature: Perpetual view generation of natural scenes from a
single image. In ICCV, 2021. 3

[51] Yuzheng Liu, Siyan Dong, Shuzhe Wang, Yingda Yin, Yan-
chao Yang, Qingnan Fan, and Baoquan Chen. SLAM3R:
Real-time dense scene reconstruction from monocular RGB
videos. In CVPR, 2025. 2

[52] Yifan Liu, Zhiyuan Min, Zhenwei Wang, Junta Wu, Tengfei
Wang, Yixuan Yuan, Yawei Luo, and Chunchao Guo.
Worldmirror: Universal 3d world reconstruction with any-
prior prompting. arXiv preprint arXiv:2510.10726, 2025.
2

[53] Mapillary. Mapillary Metropolis Dataset. https://
www.mapillary.com/dataset/metropolis. Ac-
cessed: 2025-10-18. 5, 6, 16

[54] Microsoft.

Azure Maps.

https : / / azure .
microsoft . com / en - us / products / azure -
maps. Accessed: 2025-10-04. 2, 4, 6

[55] Ben Mildenhall, Pratul P. Srinivasan, Matthew Tancik,
Jonathan T. Barron, Ravi Ramamoorthi, and Ren Ng. Nerf:
Representing scenes as neural radiance fields for view syn-
thesis. In ECCV, 2020. 2

[56] Maxime Oquab, Timoth´ee Darcet, Theo Moutakanni,
Huy V. Vo, Marc Szafraniec, Vasil Khalidov, Pierre Fernan-
dez, Daniel Haziza, Francisco Massa, Alaaeldin El-Nouby,
Russell Howes, Po-Yao Huang, Hu Xu, Vasu Sharma,
Shang-Wen Li, Wojciech Galuba, Mike Rabbat, Mido Ass-
ran, Nicolas Ballas, Gabriel Synnaeve, Ishan Misra, Herve
Jegou, Julien Mairal, Patrick Labatut, Armand Joulin, and
Piotr Bojanowski. Dinov2: Learning robust visual features
arXiv preprint arXiv:2304.07193,
without supervision.
2023. 4

[57] Linfei Pan, Daniel Barath, Marc Pollefeys, and Jo-
hannes Lutz Sch¨onberger. Global Structure-from-Motion
Revisited. In ECCV, 2024. 2

[58] Adam Paszke, Sam Gross, Francisco Massa, Adam Lerer,
James Bradbury, Gregory Chanan, Trevor Killeen, Zeming
Lin, Nataly Gimelshein, Luca Antiga, Alban Kopf, Fed-
erico Metta, Allan Chiley, Brian Stwalley, Sheng Huang,
Jiawan Jiang, Yehezkel Chen, Peng Zeng, Xiaobing Li,
James Yu, Teteya Li, Andrey Kuchaiev, Kartik Ren,
Houdong Zhang, Yanghan Shi, Jani Singh, Wenzhe Yu,
Gregory Pierson, Soumith Chintala, and Yann LeCun. Py-
torch: An imperative style, high-performance deep learning
library. In NeurIPS, 2019. 8

[59] Luigi Piccinelli, Christos Sakaridis, Mattia Segu, Yung-

10

Hsu Yang, Siyuan Li, Wim Abbeloos, and Luc Van Gool.
UniK3D: Universal camera monocular 3d estimation.
In
CVPR, 2025. 6

[60] Ming Qian, Bin Tan, Qiuyu Wang, Xianwei Zheng, Han-
jiang Xiong, Gui-Song Xia, Yujun Shen, and Nan Xue. See-
ing through satellite images at street views. arXiv preprint
arXiv:2505.17001, 2025. 3, 13, 17

[61] Ming Qian, Jincheng Xiong, Gui-Song Xia, and Nan Xue.
Sat2density: Faithful density learning from satellite-ground
image pairs. In ICCV, 2023. 3, 7, 13, 17, 22

[62] Rongjun Qin. RPC Stereo Processor (RSP)–A Software
Package for Digital Surface Model and Orthophoto Gener-
ation from Satellite Stereo Imagery. ISPRS Annals of the
Photogrammetry, Remote Sensing and Spatial Information
Sciences, 2016. 2, 3

[63] Ren´e Ranftl, Alexey Bochkovskiy, and Vladlen Koltun. Vi-

sion transformers for dense prediction. In ICCV, 2021. 4

[64] Jeremy Reizenstein, Roman Shapovalov, Philipp Henzler,
Luca Sbordone, Patrick Labatut, and David Novotny. Com-
mon objects in 3d: Large-scale learning and evaluation of
real-life 3d category reconstruction. In ICCV, 2021. 2
[65] Robin Rombach, Andreas Blattmann, Dominik Lorenz,
Patrick Esser, and Bjorn Ommer. High-Resolution Image
Synthesis with Latent Diffusion Models. In CVPR, 2022. 3
[66] Johannes L Sch¨onberger, Enliang Zheng, Jan-Michael
Frahm, and Marc Pollefeys. Pixelwise view selection for
unstructured multi-view stereo. In ECCV, 2016. 2

[67] Thomas Sch¨ops, Torsten Sattler, Christian H¨ane, and Marc
Pollefeys. A multi-view stereo benchmark with high-
In CVPR,
resolution images and multi-camera videos.
2017. 2

[68] Johannes L. Sch¨onberger

and Jan-Michael Frahm.

Structure-from-motion revisited. In CVPR, 2016. 2, 6
[69] Yujiao Shi, Dylan Campbell, Xin Yu, and Hongdong
Li. Geometry-guided street-view panorama synthesis from
satellite imagery. PAMI, 2022. 3

[70] Brandon Smart, Chuanxia Zheng, Iro Laina, and Vic-
tor Adrian Prisacariu.
Splatt3r: Zero-shot gaussian
splatting from uncalibrated image pairs. arXiv preprint
arXiv:2408.13912, 2024. 2

[71] Pratul P. Srinivasan, Richard Tucker, Jonathan T. Barron,
Ravi Ramamoorthi, Ren Ng, and Noah Snavely. Pushing
the boundaries of view extrapolation with multiplane im-
ages. CVPR, 2019. 2

[72] Stanislaw Szymanowicz, Jason Y. Zhang, Pratul Srinivasan,
Ruiqi Gao, Arthur Brussee, Aleksander Holynski, Ricardo
Martin-Brualla, Jonathan T. Barron, and Philipp Henzler.
Bolt3D: Generating 3D Scenes in Seconds. In ICCV, 2025.
17

[73] Matthew Tancik, Ethan Weber, Evonne Ng, Ruilong Li,
Brent Yi, Justin Kerr, Terrance Wang, Alexander Kristof-
fersen, Jake Austin, Kamyar Salahi, Abhik Ahuja, David
McAllister, and Angjoo Kanazawa. Nerfstudio: A modular
framework for neural radiance field development. In SIG-
GRAPH, 2023. 7

[74] Zhenggang Tang, Yuchen Fan, Dilin Wang, Hongyu Xu,
Rakesh Ranjan, Alexander G. Schwing, and Zhicheng
Yan. MV-DUSt3R+: Single-stage scene reconstruction
from sparse views in 2 seconds. In CVPR, 2025. 2

[75] Aysim Toker, Qunjie Zhou, Maxim Maximov, and Laura
Leal-Taix´e. Coming Down to Earth: Satellite-to-Street
View Synthesis for Geo-Localization. In CVPR, 2021. 3

[76] Richard Tucker and Noah Snavely. Single-view view syn-

thesis with multiplane images. In CVPR, 2020. 2

[77] U.S. Geological Survey. USGS Lidar Explorer Map.
https : / / apps . nationalmap . gov / lidar -
explorer. Accessed: 2025-10-19. 2, 6

[78] Ashish Vaswani, Noam Shazeer, Niki Parmar, Jakob
Uszkoreit, Llion Jones, Aidan N. Gomez, Łukasz Kaiser,
and Illia Polosukhin. Attention is all you need. In NeurIPS,
2017. 4

[79] Khiem Vuong, Anurag Ghosh, Deva Ramanan, Srinivasa
Narasimhan, and Shubham Tulsiani. Aerialmegadepth:
Learning aerial-ground reconstruction and view synthesis.
In CVPR, 2025. 2

[80] Jianyuan Wang. Skyseg. https://huggingface.
co/JianyuanWang/skyseg. Accessed: 2025-08-10.
6

[81] Jianyuan Wang, Minghao Chen, Nikita Karaev, Andrea
Vedaldi, Christian Rupprecht, and David Novotny. Vggt:
Visual geometry grounded transformer. In CVPR, 2025. 1,
2, 3, 4, 5, 7, 13

[82] Qianqian Wang, Zhicheng Wang, Kyle Genova, Pratul
Srinivasan, Howard Zhou, Jonathan T. Barron, Ricardo
Martin-Brualla, Noah Snavely, and Thomas Funkhouser.
Ibrnet: Learning multi-view image-based rendering.
In
CVPR, 2021. 2

[83] Qianqian Wang, Yifei Zhang, Aleksander Holynski,
Alexei A Efros, and Angjoo Kanazawa. Continuous 3d
arXiv preprint
perception model with persistent state.
arXiv:2501.12387, 2025. 1, 2

[84] Ruicheng Wang, Sicheng Xu, Cassie Dai, Jianfeng Xiang,
Yu Deng, Xin Tong, and Jiaolong Yang. Moge: Unlocking
accurate monocular geometry estimation for open-domain
images with optimal training supervision. In CVPR, 2025.
13

[85] Ruicheng Wang, Sicheng Xu, Yue Dong, Yu Deng, Jian-
feng Xiang, Zelong Lv, Guangzhong Sun, Xin Tong, and
Jiaolong Yang. Moge-2: Accurate monocular geome-
arXiv preprint
try with metric scale and sharp details.
arXiv:2507.02546, 2025. 13

[86] Shuzhe Wang, Vincent Leroy, Yohann Cabon, Boris
Chidlovskii, and Jerome Revaud. Dust3r: Geometric 3d
vision made easy. In CVPR, 2024. 2, 3, 5, 7, 13

[87] Yunsong Wang, Tianxin Huang, Hanlin Chen, and Gim Hee
Lee. Freesplat: Generalizable 3d gaussian splatting to-
wards free-view synthesis of indoor scenes. arXiv preprint
arXiv:2405.17958, 2024. 2

[88] Yifan Wang, Jianjun Zhou, Haoyi Zhu, Wenzheng Chang,
Yang Zhou, Zizun Li, Junyi Chen, Jiangmiao Pang, Chun-
π3: Scalable permutation-
hua Shen, and Tong He.
arXiv preprint
equivariant visual geometry learning.
arXiv:2507.13347, 2025. 2

[89] Zhou Wang, A.C. Bovik, H.R. Sheikh, and E.P. Simoncelli.
Image quality assessment: from error visibility to structural
similarity. TIP, 2004. 7

[90] Scott Workman and Hunter Blanton. Augmenting depth
estimation with geospatial context. In ICCV, 2021. 3

11

view image geo-localization beyond one-to-one retrieval. In
CVPR, 2021. 6, 16

[107] Xiong Zhu.

Sky-segmentation-and-post-processing.
https : / / github . com / xiongzhu666 / Sky -
Segmentation - and - Post - processing.
Ac-
cessed: 2025-08-10. 6

[108] Chen Ziwen, Hao Tan, Kai Zhang, Sai Bi, Fujun Luan, Yi-
cong Hong, Li Fuxin, and Zexiang Xu. Long-lrm: Long-
sequence large reconstruction model for wide-coverage
gaussian splats. In ICCV, 2025. 17

[91] Haofei Xu, Songyou Peng, Fangjinhua Wang, Hermann
Blum, Daniel Barath, Andreas Geiger, and Marc Pollefeys.
Depthsplat: Connecting gaussian splatting and depth.
In
CVPR, 2025. 1, 2, 7

[92] Ningli Xu and Rongjun Qin. Geospecific view generation
– geometry-context aware high-resolution ground view in-
ference from satellite views. In ECCV, 2024. 3

[93] Ningli Xu and Rongjun Qin. Satellite to GroundScape:
Large-scale consistent ground view generation from satel-
lite views. In CVPR, 2025. 3

[94] Jianing Yang, Alexander Sax, Kevin J. Liang, Mikael
Henaff, Hao Tang, Ang Cao, Joyce Chai, Franziska Meier,
and Matt Feiszli. Fast3r: Towards 3d reconstruction of
In CVPR, 2025. 1,
1000+ images in one forward pass.
2

[95] Botao Ye, Sifei Liu, Haofei Xu, Li Xueting, Marc Pollefeys,
Ming-Hsuan Yang, and Peng Songyou. No pose, no prob-
lem: Surprisingly simple 3d gaussian splats from sparse un-
posed images. In ICLR, 2025. 1, 2, 3, 7, 13

[96] Vickie Ye, Ruilong Li, Justin Kerr, Matias Turkulainen,
Brent Yi, Zhuoyang Pan, Otto Seiskari, Jianbo Ye, Jeffrey
Hu, Matthew Tancik, and Angjoo Kanazawa. gsplat: An
open-source library for gaussian splatting. JMLR, 2025. 8,
13

[97] Chandan Yeshwanth, Yueh-Cheng Liu, Matthias Nießner,
and Angela Dai. Scannet++: A high-fidelity dataset of 3d
indoor scenes. In ICCV, 2023. 2

[98] Alex Yu, Vickie Ye, Matthew Tancik, and Angjoo
Kanazawa. pixelNeRF: Neural radiance fields from one or
few images. In CVPR, 2021. 2

[99] Xianghui Ze, Beiyi Zhu, Zhenbo Song, Jianfeng Lu, and
Yujiao Shi. SatDreamer360: Geometry consistent street-
arXiv
view video generation from satellite imagery.
preprint arXiv:2506.00600, 2025. 3

[100] Kai Zhang, Sai Bi, Hao Tan, Yuanbo Xiangli, Nanxuan
Zhao, Kalyan Sunkavalli, and Zexiang Xu. Gs-lrm: Large
reconstruction model for 3d gaussian splatting. In ECCV,
2024. 17

[101] Lvmin Zhang, Anyi Rao, and Maneesh Agrawala. Adding
to text-to-image diffusion models.

conditional control
ICCV, 2023. 3

[102] Richard Zhang, Phillip Isola, Alexei A Efros, Eli Shecht-
man, and Oliver Wang. The unreasonable effectiveness of
deep features as a perceptual metric. In CVPR, 2018. 5, 7

[103] Shangzhan Zhang, Jianyuan Wang, Yinghao Xu, Nan Xue,
Christian Rupprecht, Xiaowei Zhou, Yujun Shen, and Gor-
don Wetzstein. Flare: Feed-forward geometry, appearance
and camera estimation from uncalibrated sparse views. In
CVPR, 2025. 1, 7, 17

[104] Jensen (Jinghao) Zhou, Hang Gao, Vikram Voleti, Aarya-
man Vasishta, Chun-Han Yao, Mark Boss, Philip Torr,
Christian Rupprecht, and Varun Jampani. Stable virtual
camera: Generative view synthesis with diffusion models.
arXiv preprint arXiv:2503.14489, 2025. 17

[105] Tinghui Zhou, Richard Tucker, John Flynn, Graham Fyffe,
and Noah Snavely. Stereo magnification: Learning view
synthesis using multiplane images. In SIGGRAPH, 2018.
2, 3, 7

[106] Sijie Zhu, Taojiannan Yang, and Chen Chen. Vigor: Cross-

12

Cross-View Splatter: Feed-Forward View Synthesis with Georeferenced Images

Supplementary Material

In this supplementary material, we provide additional
implementation details omitted from the main paper. We
describe our custom benchmark datasets, outline the eval-
uation protocol, present further experimental analysis of
our method, and illustrate more qualitative results of our
model’s performance alongside comparisons to baseline
methods. We further discuss the limitations of the proposed
Cross-View Splatter approach.

A. More Implementation Details

Training. We train our method with an initial learning rate
of 1 × 10−4 using the AdamW [41] optimizer (weight de-
cay 0.05, β1 = 0.9, β2 = 0.95), and apply a cosine an-
nealing schedule for 70K iterations. For training, we ini-
tialize with [36] weights and freeze ground-level patch em-
bedding, Attnframe and Attnglobal layers and fine-tune all
output heads which include the camera, depth, and Gaus-
sian prediction heads as well as our Attnmeta layers. Our
total supervision loss is given by:

Ltotal = λcamLcam + λdepthLdepth + λconstLconst

+ λheightLheight
+ λgroundLground
+ λskyLsky + λbevLBEV,

RGB + λcombinedLcombined

RGB + λsatLsat
RGB

(13)

where Lsky = Lsky depth + Lsky alpha. We set λcam = 1.0,
λdepth = 1.0, λconst = 1.0, λheight = 1.0, λground = 1.0,
λcombined = 1.0, λsat = 1.0, λsky = 0.1, and λBEV = 0.5.
Note, we utilize ground truth terrain heights only during
training for our height regression loss Lheight. At inference
time, we utilize satellite RGB images.
Gaussian rendering. For Cross-View Splatter, we are able
to render images from ground Gaussians Gground, satellite
Gaussians Gsat, and combined Gaussians Gcombined. In the
worst case, to apply our ground level RGB losses Lground
RGB ,
Lsat
we require three forward calls to the
gsplat [96] rasterizer. Instead, we do two forward calls,
one for Gground and Gsat and alpha-blend to obtain:

RGB, and Lcombined

RGB

3DGS ≈ C ground
C combined

3DGS + (1−αground)C sat

3DGS,

(14)

(cid:81)i−1

i=1αground,i

where αground = (cid:80)M
j=1(1−αground,j) is the ac-
cumulated transparency for ground Gaussians. This formu-
lation is not strictly equivalent to rendering the unified set
Gcombined = Gground ∪ Gsat, because satellite Gaussians that
would occlude ground Gaussians along the camera ray are
implicitly omitted in Eq. (14).
Scene normalization. The choice of scene normalization
during training is a critical design choice. Approaches vary,

including scaling by ground truth depth maps [81, 84, 86]
or camera baseline distances [95], or adopting a fully met-
ric coordinate system [17, 85]. As mentioned in Sec. 3.4,
we adopt the per-batch ℓ2-norm scaling derived from back-
projected depths [81, 86] to normalize the depth and pose
of the ground-level imagery. A crucial difference is that
we also regress height maps hsat relative to I ground
from or-
thoimages with a known spatial resolution rsat (expressed in
pixels per meter). The spatial resolution rsat is used to map
between satellite pixel space and world coordinates. Al-
though we regress a single per-pixel scalar value for height
maps, its spatial consistency with the ground level depth
and camera poses is paramount. Therefore, we integrate
hsat and rsat into the same normalization scheme. Specifi-
cally, we compute a scalar value s with:

0

s =

1
M

M
(cid:88)

j=1

∥µj∥2, where µj = backproject(dj, Kj, Tj).

ˆd = d
s ,

(15)
s is then used to normalize all metric quantities during train-
ing: camera poses, depth maps, height maps, and the satel-
ˆhsat =
lite spatial resolution factor: ˆT = T
s ,
hsat
ˆrsat = s · rsat. We then train our network to regress
s ,
values in this normalized space.
Height ambiguity. We have one unknown degree of free-
dom in our training data, mainly the height of the ground
level camera with respect to the BEV height maps. We fol-
low prior works [60, 61] and set the ground level height to
2 meters off the ground for all datasets. Due to this ambi-
guity, it is possible that the satellite-to-ground level renders
are not perfectly aligned with ground perspectives.

B. Geoaligned Benchmark Dataset

Benchmark alignment. We introduce a new task, novel-
view synthesis with geolocalized images, and construct an
evaluation dataset that remains in-domain with prior work
to ensure fair comparison. Neither the Tanks and Tem-
ples (Table 2) nor the DL3DV-Benchmark (Table 3) datasets
provide GPS metadata for geolocating ground-level images.
We thus perform manual alignment to localize scenes. We
first identify cues in the input images, such as street signs,
building names, or distinctive landmarks (e.g., statues or
monuments) and use these to obtain approximate GPS co-
ordinates via Google Maps.

After establishing a coarse estimate, we refine the lo-
calization by projecting sparse COLMAP reconstruction
points to satellite imagery. We used COLMAP reconstru-
tions provided by DL3DV. For Tanks and Temples, we used

13

Figure 10. Benchmark geoalignment tool. We manually align COLMAP reconstructions to satellite imagery for 10 scenes from Tanks
and Temples and 40 scenes from DL3DV-Benchmark datasets. Top: satellite image. Bottom-left: aligned COLMAP pointcloud. Bottom-
right: visualization of points projected to a scene image.

camera intrinsics and camera poses provided by the dataset
and ran ‘colmap point triangulator’ command to generate
the sparse reconstruction.

We then manually find translation, rotation, and scal-
ing factor that aligns the point cloud to satellite imagery
with known spatial resolution, transforming scenes to met-
ric space. In Fig. 10 we visualization the alignment process
with a scene from the DL3DV-Benchmark dataset. Since
the COLMAP reconstructions for these scenes are rather
dense, we hypothesize that this manual alignment is ac-
curate within a few meters, but not pixel-perfect. We will
release the aligned COLMAP poses and location informa-
tion for our benchmark scenes to facilitate further research
in this area. We visualize satellite imagery and ground im-
ages for Tanks and Temples samples in Fig. 11 and DL3DV-
Benchmark in Fig. 12.

Test split creation. We construct our context and target
view splits such that we have a range of increasingly chal-
lenging and representative scenarios where overlap is re-
duced.

To compute frame overlap for a frame pair, we compute

the IOU of visible COLMAP tracked points. We count the
number of COLMAP tracked points visible in both frames
and divide by the union of points across frames.

For all splits, we pick the first image in the sequence as a
context view. For the 2 and 3 context-view splits, we greed-
ily select context frames that most closely satisfy a target
IOU overlap to the first context image (0.15 for DL3DV
and 0.25 for Tanks and Temples). We then select four target
frames that each satisfy an average IOU to selected con-
text frames. Those targets are 0.02, 0.05, 0.07, and 0.1 for
DL3DV and 0.03, 0.07, 0.1, and 0.15 for Tanks and Tem-
ples.

We’ve found that the same targets IOUs don’t yield the
desired behavior across datasets given differences in how
COLMAP reconstructions were created and the image res-
olution affecting the number and coverage of tracked points.
Therefore, we select a different set of target IOU values.

Evaluating baselines. We evaluate all baselines using
their publicly available code and pretrained weights, strictly
following each method’s recommended evaluation proto-
col. MVSplat and DepthSplat require ground-truth camera

14

Barn

Courthouse

Family

Horse

Ignatius

Lighthouse

Playground

Temple

Truck

Figure 11. Our Tanks and Temples benchmark. Visualization of satellite and ground level images.

Figure 12. Our DL3DV benchmark. Visualization of satellite and ground level images.

15

Satellite

GT Height Map

Panorama

Perspective Images

Perspective Images

Depths

]
6
0
1
[
R
O
G
V

I

]
6
0
1
[
R
O
G
V

I

]
3
5
[
s
i
l
o
p
o
r
t
e

M

]
3
5
[
s
i
l
o
p
o
r
t
e

M

Figure 13. Training data visualization. We showcase our training data that consists of satellite images and terrain height maps aligned
with ground level images.

poses for novel-view synthesis. NoPoSplat first reconstructs
a splat and then refines each novel camera pose for 200 it-
erations to align it with the reconstruction. Long-LRM uses
Plucker rays for the target-views. AnySplat performs two
forward passes: one using only the context views, and an-
other using both context and target views; the latter pro-
vides estimated target poses that are then used to evaluate
the context-only model. We adopt the same evaluation set-
tings as AnySplat for our Cross-View Splatter evaluation
protocol.

C. Training Data

Dataset reproducibility.
Our satellite API sources
(Google, Azure, Esri) have licensing constraints on shar-
ing. Therefore, we are unable to directly share raw satellite
images; however, code to query data for georeferenced lo-
cations can be provided; although, exact replication of train-
ing data is uncertain due to the black-box nature of the APIs
that can change with time. For our terrain height data, we
are able to release the full raw training data.
VIGOR[106].
The original VIGOR dataset contains
panorama images with non-centered satellite images with
large zoom levels. We regenerate the dataset satellite im-
ages such that they are centered at the panorama latitude,

longitude location. We also generate height maps for these
locations. We create perspective images with 90◦ FOV from
the panoramas and sample these as our context and target
images during training.
Metropolis [53]. The Mapillary Metropolis dataset pro-
vides high-resolution satellite imagery, perspective driv-
ing images (captured from forward, backward, left, and
right cameras), panoramas, and MVS depth maps. We use
the original satellite images and extract centered crops at
ground-level positions. We also project Lidar depths to
satellite images using the GDAL [26] library and these serve
as our height maps. The forward and backward perspective
images suffer from severe occlusions caused by the vehi-
cle itself, and we observed that training directly on this data
leads to degraded reconstruction quality due to multi-view
inconsistencies. To mitigate this, we mask out thge vehicle
using binary masks generated by SAM2.

We visualize various training data samples in Fig. 13.

D. Discussion of baselines

AnySplat [36]. We use AnySplat model at https:
//github.com/InternRobotics/AnySplat for
our model initialisation and comparisons. The model was
trained on DL3DV-10K [49] dataset, however the 140

16

scenes used in DL3DV-Benchmark split were removed
from the training split, see https://github.com/
InternRobotics/AnySplat/issues/9.

Long-LRM [108].
Long-LRM also removes the 140
scenes used in DL3DV-Benchmark split from the train-
ing set, see https://github.com/arthurhero/
Long- LRM?tab=readme- ov- file#long- lrm-
evaluation-results.

FLARE [103].
Unfortunately, FLARE uses a cus-
tom train/test split of original DL3DV-10K, see https:
/ / github . com / ant - research / FLARE / blob /
main/assets/DL3DV.json. Thus, their training set
includes scenes from DL3DV-Benchmark making compar-
ison unfair.

Furthermore, FLARE trains on Megadepth dataset [47],
which contains scenes of Tanks and Temples dataset [42],
e.g. scenes in folders 5000, 5001, 5002, 5003, 5004, 5005,
5006, 5007, 5008, 5009, 5010, 5011, 5012, 5013.

As a result, we omit direct evaluation of FLARE on our

benchmarks.

Non-public baselines.
The paper does not show com-
parisons to some closely related methods. This is due to
the fact that our evaluation method requires GPS locations
for input images, so we cannot compare scores on exist-
ing benchmarks. We thus re-run baselines on our geolocal-
ized evaluation scenes. For some methods, there was no
code available to run at the time of the submission and re-
implementation is non-trivial, see answer to “Can reviews
request comparison to closed source?” on CVPR Reviewer-
Guidelines page*.

Below we list some of the competing methods that we
aim to add to the evaluation table when official implemen-
tations are available.

GS-LRM [100].
At the time of submission no code
or model is available on the project web page https:
//sai-bi.github.io/project/gs-lrm/.

Bolt-3D [72].
At the time of submission no code or
model is available on the project web page https://
szymanowiczs.github.io/bolt3d.

Sat2Density++ [60].
the time of submission a
pretrained model
is not available on the project web
page https : / / qianmingduowan . github . io /
sat2density-pp/.

At

E. More Experimental Analysis

Here we provide more experimental analysis of the design
choices of our proposed Cross-View Splatter.

*https : / / cvpr . thecvf . com / Conferences / 2025 /

ReviewerGuidelines

GT

SEVA

Ours

Figure 14. Qualitative comparison to SEVA. SEVA is a gener-
ative based model capable of hallucinating unseen areas whereas
our Cross-View Splatter is a feed-forward approach that predicts
geometry only for visible regions in ground images and satellite
image.

E.1. Comparison to Diffusion Based Method

We compare our method to Stable Virtual Camera (SEVA)
[104], which is a state-of-the-art diffusion model for view-
synthesis that takes in ground-level imagery and target ren-
der poses. We show qualitative renders in Fig. 14 and quan-
titative results in Tab. 5.

E.2. GPS Sensitivity Analysis

We conduct satellite alignment sensitivity analysis in Tab. 6,
simulating GPS noise and showing that Ours is robust to
noise. Specifically, we add Gaussian noise to the 3DoF
translation and rotation at increasing intervals (σ) and re-
port mean and variance after five runs (random seeds). As
satellite images have a lower sampling density compared to
ground views, minor coordinate shifts do not significantly
impact ground NVS renders.

F. More Qualitative Analysis

We show more qualitative renders from our model.
In
Fig. 16 we show more comparisons to baseline methods.
In Fig. 17 we visualize side-by-side comparisons of our
ground only model (referred to as Ground in the main pa-
per) and our satellite enabled full model (referred to as
Combined in the main paper) to visually demonstrate the
improved coverage and completeness obtained from our
full model.
In Fig. 18 we visualize the outputs from the
satellite branch independently. Finally, in Fig. 19 we com-
pare our satellite branch predictions to those obtained from
Sat2Density [61]. We observe that we obtain more detailed
BEV height map estimates as well as more realistic geome-
try when we render ground views from the height estimates.

17

Table 5. Comparison to diffusion based SEVA model on our geoaligned Tanks and Temples benchmark.

Method

SEVA

Ours

GT Pose?
✓

1 context view

2 context views

3 context views

PSNR↑

SSIM↑

LPIPS↓

PSNR↑

SSIM↑

LPIPS↓

PSNR↑

SSIM↑

LPIPS↓

10.39 0.3024

0.6066

12.09

0.3614

0.5284

12.65

0.3723

0.5034

Combined

-

11.13

0.3764

0.6286

11.67

0.3725

0.5984

12.00

0.3855 0.5699

Table 6. GPS sensitivity analysis results for the 1-context view
setting for Combined (Cross-View Splatter) method on Tanks &
Temples.

Trans. Noise (σ)

Combined PSNR↑ Rot. Noise (σ)

Combined PSNR↑

0m (Manual aligned)
1m
3m
5m

11.13
11.09 ± 0.04
11.13 ± 0.06
11.12 ± 0.04

0◦ (Manual aligned)
5◦
10◦
15◦

11.13
11.14 ± 0.03
11.16 ± 0.18
11.11 ± 0.12

Figure 15. Limitations of satellite imagery. Notice how a build-
ing has been rebuilt and expanded in the right frame compared to
the left taken a few years ago. This is Family scene in Tanks and
Temples.

G. Limitations

Our method struggles in scenarios where the ground-level
camera observes directions that fall outside the satellite or-
thographic view. For example, when looking upward to-
ward the sky or downward at the ground. Because these
look-at directions are not seen in the BEV views, their ge-
ometry cannot be reliably inferred. The approach is also
unsuitable for environments that are not visible from above,
such as indoor scenes, tunnels, underpasses, or structures
with significant overhangs. Additionally, in small-baseline,
high-overlap input views, the advantages of incorporating
satellite information diminishes, since ground-level geom-
etry alone already provides sufficient coverage. Finally,
our BEV training data is sourced primarily from USA city
regions, which limits the model’s generalization to geo-
graphic areas with different styles, satellite characteristics,
or geography. There can also be inconsistencies in the satel-
lite imagery itself; for example, if there has been a long
temporal gap between satellite acquisition and ground-level
capture. We illustrate such a case in Fig. 15.

18

Figure 16. Qualitative baseline comparisons. Additional qualitative comparisons of various baselines on our georeferenced Tanks and
Temples dataset.

19

GT

Ground-Only

Full Model

GT

Ground-Only

Full Model

n
r
a
B

s
u
i
t
a
n
g
I

y
l
i

m
a
F

d
d
d
4
3
c
d
b
0
c
8
0
c
c

Figure 17. Cross-View Splatter Ground-Only vs Full-Model. We visualize the benefit of Cross-View Splatter’s satellite branch on
qualitative rendering on the Tanks and Temples and DL3DV benchmarks. Our Full-Model achieves better coverage and completeness
compared to ground only imagery in sparse-view settings.

20

Satellite

Ground Image

Pred Height

Confidence

Gground

Gcombined

Sat-to-Ground

Figure 18. Cross-View Splatter satellite qualitative. We show visuals of our full-model satellite head predictions on our benchmark
scenes. The first two rows are the inputs to the model, i.e. a BEV perspective and a ground level image. We predict height maps,
confidence values, ground level splats, and satellite splats that can then be rendered to ground level views.

21

Height Predictions

Ours

Sat2Density

Sat2Ground Predictions
Ours

Sat2Density

GT

Satellite

Ground Image

Figure 19. Sat2Density [61] comparison. We compare our predictions (Columns 1-4) with Sat2Density height estimates and Sat2Density
ground renders against the Ground Truth inputs (Columns 5-6). Both models get the same satellite image and ground image as inputs.

22

