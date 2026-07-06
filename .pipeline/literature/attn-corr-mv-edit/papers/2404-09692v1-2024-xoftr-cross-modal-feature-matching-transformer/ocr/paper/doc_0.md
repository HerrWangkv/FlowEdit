4
2
0
2

r
p
A
5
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
2
9
6
9
0
.
4
0
4
2
:
v
i
X
r
a

XoFTR: Cross-modal Feature Matching Transformer

¨Onder Tuzcuo˘glu1,3 Aybora K¨oksal1,3 Bu˘gra Sofu4

Sinan Kalkan2,3 A. Aydın Alatan1,3

1 Dept. of Electrical and Electronics Eng. 2 Dept. of Computer Eng.
3 Center for Image Analysis, Middle East Technical University, Ankara, Turkey
4 ROKETSAN Inc., Ankara, Turkey
1,2,3{tuzcuoglu.onder, aybora, skalkan, alatan}@metu.edu.tr, 4bugra.sofu@roketsan.com.tr

Abstract

We introduce, XoFTR, a cross-modal cross-view method
for local feature matching between thermal infrared (TIR)
and visible images. Unlike visible images, TIR images are
less susceptible to adverse lighting and weather conditions
but present difficulties in matching due to significant tex-
ture and intensity differences. Current hand-crafted and
learning-based methods for visible-TIR matching fall short
in handling viewpoint, scale, and texture diversities. To
address this, XoFTR incorporates masked image model-
ing pre-training and fine-tuning with pseudo-thermal im-
age augmentation to handle the modality differences. Addi-
tionally, we introduce a refined matching pipeline that ad-
justs for scale discrepancies and enhances match reliabil-
ity through sub-pixel level refinement. To validate our ap-
proach, we collect a comprehensive visible-thermal dataset,
and show that our method outperforms existing methods
on many benchmarks. Code and dataset at https://
github.com/OnderT/XoFTR.

1. Introduction

Matching local features across different views of a 3D scene
is a fundamental step for e.g. visual camera localization
[11, 64], homography estimation [24], and structure from
motion (SfM) [66]. Matching features between visible-
thermal images is a special case in image matching. Un-
like visible images, thermal infrared (TIR) images are ro-
bust against adverse light and weather conditions such as
rain, fog, snow, and night [19, 40]. However, visible-TIR
image matching faces challenges due to differences in tex-
ture characteristics and nonlinear intensity differences be-
tween the thermal and visible spectra, stemming from dis-
tinct radiation mechanisms: Thermal images depict thermal
radiation, while visible images capture reflected light [47].
TIR cameras also typically have lower resolution and field
of view [40, 71], affecting matching performance.

To match TIR-visible images, many hand-crafted [10,
29, 35, 37, 45] and learning-based [1, 8, 15, 17, 55] methods

Figure 1. Our XoFTR provides significant improvements over
LoFTR [69] on visible and thermal image pairs. Only the inlier
matches after RANSAC are shown, and matches with epipolar er-
ror below 5 × 10−4 are drawn in green.

have been proposed. Despite the promising results reported,
performances across different viewpoints, scales, and poor
textures have been sub-optimal. Learning-based methods
for visible image matching have addressed many of these
challenges but often overlook extreme modality differences
in thermal-visible pairs [14, 38, 49, 69, 89].

To address this gap, our study endeavors to extend the
methods for visible image matching advancements to the
visible-TIR matching problem, choosing the LoFTR net-
work [69] as our baseline model. LoFTR, recognized for its
effectiveness in matching through the use of self-attention
layers and a correlation-based refinement at the subpixel
level, is robust in challenging scenarios, partially also due
to the training on the MegaDepth dataset [46]. However,
visible-only training sets limit performance in visible-TIR
matching. To address this, we propose a two-stage ap-
proach adapting (i) masked image modeling (MIM) pre-
training and (ii) fine-tuning with augmented images.
In-
spired by PMatch’s MIM [89], our strategy introduces the
model to TIR-visible differences, enhancing overall perfor-
mance. For fine-tuning, we use a robust pseudo-TIR image

XoFTR (Ours)LoFTRerr_t: 0.95 °err_R: 0.39 °Precision(5.00e-04) (82.2%): 466/567err_t: 54.40 °err_R: 16.17 °Precision(5.00e-04) (46.7%): 7/15 
 
 
 
 
 
augmentation method to adapt to modality-induced varia-
tions, extending the cosine transform [27, 83].

As highlighted in prior work [38], LoFTR faces chal-
lenges with scale differences, often in thermal imaging due
to lower resolutions and narrower fields of view. Inspired
by AdaMatcher [38], we introduce one-to-one and one-to-
many matches at 1/8 the original resolution during coarse
matching and propose a fine matching pipeline that up-
scales these matches to 1/2 scale with a customized decoder
for both pre-training and fine-tuning, enhancing visible-
thermal matching. Re-matching at 1/2 scale filters low-
confidence matches, improving reliability of textural struc-
tures. Matches are then refined at sub-pixel level using
a regression mechanism, preventing a point in one image
matching with multiple points in the other.

The absence of a suitable urban visible-thermal bench-
mark has led us to develop a new dataset for evaluating
our method, covering a wide range of viewpoint differences
and weather conditions (sunny and cloudy) for comprehen-
sive evaluation. We also evaluate our method’s homogra-
phy estimation performance on publicly available datasets,
demonstrating that it surpasses strong baselines, achieving
state-of-the-art performance.
Contributions. Our main contributions are as follows:
• We introduce a novel

two-stage training approach
for visible-thermal image matching, addressing dataset
scarcity by leveraging masked image modeling pre-
training and fine-tuning with augmented images.

• We propose an innovative fine matching pipeline suitable
for the pre-training phase of visible-thermal image match-
ing, enabling one-to-many matching and ensuring reliable
texture matching at a reduced scale of 1/2.

• We curate a novel challenging visible-TIR image match-
ing dataset covering various viewpoint differences and
weather conditions.

• Through rigorous experiments, we show that our ap-
proach outperforms strong baselines, achieving state-of-
the-art results in visible-thermal image matching.

2. Related Work

Local Feature Matching. Detector-based methods for lo-
cal feature matching can be categorized into handcrafted
and learning-based approaches. Following the success of
[9, 12, 54, 61], handcrafted methods used to be popular be-
fore the rise of deep learning based techniques [25, 70, 84].
Deep networks such as Superpoint [20] and R2D2 [59] in-
troduced self-supervised models and joint learning tech-
niques for improved keypoint detection and descriptor dis-
crimination. Graph-based methods such as SuperGlue [63]
and LightGlue [49] improved efficiency and matching ac-
curacy through graph neural networks and optimized algo-
rithms.

Method
LoFTR [69]
DKM [26]
Shape-Former [15]
MIVI [23]
AdaMatcher [38]
PMatch [89]
XoFTR

Year Multimodal Multiview
2021
2023
2023
2023
2023
2023
Ours

✓
✓
×
×
✓
✓
✓

×
×
✓
✓
×
×
✓

Table 1. A comparative study of our approach with prior work.

areas, a problem which is mitigated in detector-free end-to-
end learning-based methods [26, 60, 72, 73, 87]. The use
of Transformer in detector-free matching provided state-of-
the-art results [14, 38, 69, 80, 89]. A prominent example,
LoFTR [69], utilizes a Transformer architecture for local
image feature matching, generating matches from coarse
to fine, especially in low-texture regions. Other more re-
cent examples include AdaMatcher [38] and PMatch [89].
AdaMatcher tackles large-scale and viewpoint variations
with an innovative feature interaction module and adaptive
matching for precise patch-level accuracy. PMatch [89] re-
defines dense geometric matching through a novel approach
to masked image modeling, a cross-frame transformer, and
a unique loss function that improves performance in tex-
tureless areas.

While all these methods attain high performances in visi-
ble imagery, their application to multimodal visible-thermal
pairs is limited. Some studies focus to fill this gap, ranging
from handcrafted techniques [10, 29, 36, 50, 51] to learning-
based solutions [1, 3, 7, 17, 55, 76]. ReDFeat [18] re-
couples detection and description constraints with a mutual
weighting strategy, increasing the training stability and the
performance of the features. Shape-Former [15] and MIVI
[23] represent advanced matching methods for multimodal
image pairs, emphasizing feature matching and structural
consensus.

As summarized in Tab. 1, proposed work distinguishes
itself from previous approaches by supporting both multi-
modality and multiview simultaneously. XoFTR is robust
across various angles and scales, as well as textures on ob-
jects in images of different modalities.
Unsupervised Pre-training in Vision. Following BERT
[22] and GPT [58] in NLP, unsupervised pre-training (UPT)
has become widely used in computer vision, notably with
DINO [13]. Inspired by context autoencoders [57], denois-
ing autoencoders [75], and masked language modeling as a
UPT task in BERT, many studies [6, 86, 88] has been intro-
duced MIM as a UPT for learning useful representations of
images by predicting masked image regions. Approaches
using MIM explored different masking and UPT strategies:
e.g., the Masked Autoencoder (MAE) [34] focuses on par-
tially observed patches, whereas SimMIM [81] operates by
random selection from fully observed patches.

Detector-based approaches often struggle in low-texture

Despite the unprecedented success of UPT strategies in

tasks using RGB imagery, the research on UPT in multi-
modal settings has been sparse and only very recent. Multi-
MAE [4] is one of the few attempts that enhances cross-
modal learning by reconstructing masked patches from
different modalities, improving task performance without
needing specific multi-modal datasets. Complementary
Random Masking [68] targets RGB-Thermal segmentation
with unique masking and self-distillation approach, reduc-
ing modality dependency. Additionally, a multi-modal
transformer [16] employs masked self-attention for efficient
learning with incomplete multi-modal data.

Our presented approach differs from the aforementioned
studies on multi-modal UPT by introducing a scheme to
adapt the paired pre-training method of PMatch [89] to the
network structure of LoFTR for Visible to Thermal image
applications. This method is adaptable for both pre-training
and fine-tuning stages.
RGB - Thermal Image Conversion. The literature dis-
cusses hand-crafted and learning-based methods for RGB to
thermal image conversion. One of the simplest yet notewor-
thy hand-crafted approaches is the cosine transform, intro-
duced by Fookes et al. [27] and further explored by Yaman
and Kalkan [83]. This method is simple and computation-
ally light but produces images lacking true thermal charac-
teristics.

To generate more realistic thermal imagery, several stud-
ies have introduced learning-based methods for RGB to
TIR, e.g., using Generative Adversarial Network (GAN)
based unpaired image to image translation [21, 42, 85, 90].
The central goal in such approaches is to understand the
correlation between RGB an TIR images and simulate ther-
mal image as realistic as possible. However, GANs may
generate artifacts, if test images differ significantly from
training data. To mitigate this, contrastive learning [56] and
dual contrastive learning [30] have been proposed. A multi-
domain translation network introduced by Lee [44], and its
edge-preserving modification [43], use separate vectors for
content and style, aiding in domain translation and preserv-
ing edges, respectively, even in the absence of annotated
TIR datasets.

Despite these recent advancements, generative networks
for TIR conversion still produce outputs with assumptions
and artifacts, leading to pixel inaccuracies [19]. Therefore,
the cosine transform method is preferred for the purposes of
this work due to its reliability.

3. Methods

Our method XoFTR utilizes a ResNet-based [33] CNN
for multi-scale feature extraction from visible and thermal
images, integrating three modules: coarse-level and fine-
level matching modules, and a sub-pixel refinement mod-
ule, for precise image match predictions at multiple resolu-
tions. Starting with feature extraction, the approach pro-

gresses through coarse and fine-level matching to deter-
mine image feature correspondence across scales, and con-
cludes with sub-pixel refinement for accurate match local-
ization. We introduce a new paired masked image model-
ing (MIM) method of PMatch [89] for semi-dense match-
ing, pre-training with real image pairs and fine-tuning with
pseudo-thermal images created from visible image datasets
through cosine transform augmentation. An overview of the
proposed method is presented in Fig. 2.

3.1. Coarse-Level Matching Module

1/8, F B

The coarse-level matching module aims to predict matches
at a 1/8 scale of the original image resolution using coarse-
level features F A
1/8 derived from the CNN backbone.
Unlike the original LoFTR architecture, which employs
one-to-one assignment for coarse-level match predictions,
we adopt the many-to-one/one-to-many/one-to-one assign-
ment strategy proposed in AdaMatcher [38]. This ap-
proach addresses feature inconsistency caused by large-
scale or viewpoint variations common in visible-thermal
image matching, eliminating the need for manual methods
such as image cropping.

LoFTR Module: We directly adopted the LoFTR module
[69], which consists of linear self- and cross-attention [41]
blocks, to correlate the feature maps F A
1/8 and F B
1/8, provid-
ing refined feature maps denoted as ˆF A
1/8 and ˆF B
1/8.
1/8 and ˆF B
1/8, firstly, the simi-

Matching Layer: Given ˆF A
larity matrix S is calculated as:

S(i, j) =

(cid:68)

·

1
τ

Linear( ˆF A

1/8(i)), Linear( ˆF B

1/8(j))

(cid:69)

,

(1)

where Linear(·) is linear layer, i and j indices of features
in feature map ˆF A
1/8, and ⟨·, ·⟩ stands for the inner
product. Inspired by [38], coarse-level matching probability
matrices are obtained by:

1/8 and ˆF B

P 0(i, j) = Softmax (S (i, ·))j ,
P 1(i, j) = Softmax (S (·, j))i .

(2)

From the matching probability matrices P 0, we select
pairs (i, j) as matches when the corresponding confidence
values are higher than a threshold value θc and than any
other element along its rows. Similarly, for P 1, indexes
higher than the threshold and other elements in the column
were selected as match predictions. We represent coarse-
level match predictions as:

Mc = {(cid:0)˜i, ˜j(cid:1) | P 0(˜i, ˜j) = max

k

P 0(˜i, k), P 0 (cid:0)˜i, ˜j(cid:1) ≥ θc}

(cid:91)

{(cid:0)˜i, ˜j(cid:1) | P 1(˜i, ˜j) = max

k

P 1(k, ˜j), P 1 (cid:0)˜i, ˜j(cid:1) ≥ θc}.

(3)

3.2. Fine-Level Matching Module

Given the coarse-level match predictions (Mc), FLMM is
employed to attain matches at the 1/2 scale of the origi-

Figure 2. Overview of the proposed method. XoFTR consists of four modules: (1) A CNN backbone which extracts features at scales of
1/8, 1/4, and 1/2. (2) The coarse-level matching module (CLMM), which correlates the features and creates coarse-level match predictions
(at 1/8 scale), allowing one-to-one and one-to-many assignment. (3) The fine-level matching module (FLMM), which re-matches coarse-
level match predictions at 1/2 scale and creates fine-level match predictions, filtering low-confidence matches. (4) The sub-pixel refinement
module (SPRM) for refining fine-level match predictions at the sub-pixel level with a regression mechanism, preventing a point in one image
from matching with multiple points in the other image.

nal image resolution. For this purpose, we designed a cus-
tomized decoder architecture that permit it to be used both
in the pre-training phase and to carry the information pro-
cessed by the LoFTR module to upper layers, enhancing
fine-level visible-thermal matching ability. Furthermore,
matches at the 1/2 scale undergo reassessment based on
confidence values, enabling the selection of texturally more
reliable matches.

In the decoder structure, firstly, we concatenate ˆF A
1/8 and
F A
1/8 along the channel dimension. Then, we apply a point-
wise convolution, decreasing the channel size to be equal
to the channel size of F A
1/4, followed by a depth-wise con-
volution operation with a kernel size of 3 × 3. The same
procedure is applied to ˆF B
1/8 and F B
(cid:16)
Conv1×1( ˆF ∗

1/8. More formally:

1/8 = Conv3×3

1/8 ∥ F ∗

(cid:17)
1/8)

¯F ∗

(4)

,

3×3, f B

1/2, F B

1/4, F B

1/8, ¯F B

1/8}, {F A

3×3} and {f A

1/4} and {F A

where ∗ is either A or B. For each coarse match (˜i, ˜j), we
crop pairs of local windows at corresponding locations from
{ ¯F A
1/2} with sizes
(1 × 1), (3 × 3) and (5 × 5) respectively. For one match
pair (˜i, ˜j), these windows are denoted as {f A
1×1},
5×5, f B
{f A
5×5}. If an index i or j is ob-
served more than once in matches, the corresponding win-
dow is copied more than once for each pair (˜i, ˜j). Next, to
pass information between local window layers, we down-
sample the channel dimension of f A
1×1 and concatenate with
f A
3×3, and then pass it through a transformer layer with
a self-attention. From the output of the transformer, the
windows are splinted back and denoted as ¯f A
3×3.
These steps can be formulated as:

1×1 and ¯f A

1×1, f B

{ ¯f A

1×1, ¯f A

3×3} = Split

(cid:16)

Trself

(cid:16)

Cat(Down(f A

1×1), f A

3×3)

(cid:17)(cid:17)

,

(5)

where Cat and Split are token-wise concatenation and

splitting operation. Trself is a transformer layer with self-
attention, and Down denotes downsampling along the chan-
nel dimension. The same procedure is applied to f B
1×1 and
3×3 as well with outputs ¯f B
f B
3×3. After this step, to
pass information across images, we use another transformer
3×3 and ¯f B
layer with cross-attention between ¯f A
3×3, where
the outputs are denoted as ˜f A
3×3 and ˜f B
3×3 as expressed by
{ ˜f A
3×3, ¯f B
3×3} = Trcross( ¯f A
3×3) where Trcross is trans-
former layer with cross-attention.

1×1 and ¯f B

3×3, ˜f B

3×3, f B

Next, we apply the same steps from the start for win-
5×5} and { ˜f B
5×5}, and obtain the
5×5. For every coarse match predic-
˜i,˜j
f between fine-level win-
τ ·
5×5(j)⟩. Then, we employ dual-softmax oper-
˜i,˜j
f :

dow pairs { ˜f A
3×3, f A
outputs ˜f A
5×5 and ˜f B
tion (˜i, ˜j), the similarity matrix S
dows ˜f A
⟨ ˜f A
ation to obtain fine-level matching probability matrix P

˜i,˜j
5×5 is calculated by S
f

5×5 and ˜f B

5×5(i), ˜f B

(i, j) = 1

P

˜i,˜j
f (i, j) = Softmax

(cid:16)

S

˜i,˜j
f

(i, ·)

(cid:17)

j

· Softmax

(cid:16)

S

˜i,˜j
f

(·, j)

(cid:17)

i

.

(6)

Finally, for each coarse match prediction (˜i, ˜j), we select
˜i,˜j
the pairs (ˆi, ˆj) for which P
f (i, j) is higher than a thresh-
old of θf and all other elements to obtain fine-level match
predictions Mf . As a result for each coarse-level match
prediction (˜i, ˜j), we constructed a fine-level match predic-
tion (ˆi, ˆj).

In the employed transformer architectures, we use
vanilla attention [74] and bidirectional attention [49, 77] for
self and cross-attention layers respectively making it more
robust to input variations without increasing computational
complexity due to small window size and shared query and
key projections. Furthermore, we add absolute positional
bias to each window feature before sending it to transformer

LoFTRModuleCoarse Match�ng LayerCoarse Match�ng Matr�cesMLP &Tanh(.)Channel W�se Concatenat�onCNN Feature Extract�on BackboneCoarse Level Match�ng ModuleSub-p�xel Ref�nement ModuleConcatenat�on& Self-Attent�onCross-Attent�onConcatenat�on& Self-Attent�onConcatenat�on& Self-Attent�onCross-Attent�onF�neMatch�ng Matr�xConcatenat�on& Self-Attent�onF�ne Level Match�ng ModuleF�ne Match�ng Layer,,,𝑓3×3𝐴𝑓1×1𝐴𝑓1×1𝐵𝑓3×3𝐵𝐻𝐴8×𝑊𝐴8𝐻𝐵8×𝑊𝐵8𝑃0𝑃1For each coarse-level match pred�ct�on 𝐼𝐴𝐼𝐵5×55×5For each f�ne-level match pred�ct�on 𝛿𝑥𝐴,𝛿𝑦𝐴𝛿𝑥𝐵,𝛿𝑦𝐵layers to leverage position information effectively. Inspired
from [32, 53], we utilize a 2-layer MLP to embed the abso-
lute 2D token location into the feature dimension.

3.3. Sub-pixel Refinement Module

In this module, we convert fine-level match predictions to
sub-pixel matches by defining a simple regression mecha-
nism on matches. In contrast to [79], we regress pixel loca-
tions for both images. For this purpose, we concatenate the
feature vectors of ˜f A
5×5 at (ˆi, ˆj) and apply MLP
layer and Tanh function to jointly regress local sub-pixel
coordinates δxA , δyA , δxB , δyB as follows:

5×5 and ˜f B

{δxA , δyA , δxB , δyB } = Tanh

(cid:16)

MLP( ˜f A

5×5(ˆi) ∥ ˜f B

(cid:17)
5×5(ˆj))

.

(7)

Then, sub-pixel matches (ˆxA, ˆxB) ∈ Msub are obtained
by summing local sub-pixel coordinates and coordinates of
fine-level matches on the images. The sequence of fine-
level matching followed by sub-pixel refinement for each
coarse match allows us to prevent one point in image I A
from being matched to more than one point in the other im-
age I B and vice versa.

3.4. Masked Image Modeling

Before learning to match RGB-IR images, we introduce our
model to real multi-modal image pairs with non-linear in-
tensity differences belonging to visible and thermal spectra
by utilizing MIM pre-training.
Inspired by Pmatch [89],
we pre-train our network to reconstruct randomly masked
visible-thermal image pairs while conveying pre-trained en-
coder and decoder layers together to the fine-tuning task.

Masking Strategy: To use different scale feature maps in
the encoder layer used in FLMM, we create the mask in
the fine-scale and upscale it up to the original image resolu-
tion as in ConvNextv2 [78]. For both images, the masks are
generated randomly to cover 50% of the image with 64×64
size patches. Instead of 32 × 32 as in [78, 81, 89], we use
64 × 64 patches with a larger input image size of 640 × 410
to enable the network to learn intensity differences in ther-
mal and visible spectra in more detail. We start the masking
procedure by applying the binary masks directly on the in-
put images to avoid leakage of masked patches. After pass-
ing through the CNN backbone, similar to [6, 81, 89], we
use learnable masked token vectors to replace the masked
1/8, F A
patches on feature maps F A
Decoder: After the LoFTR module, we directly employ the
decoder architecture in FLMM to reconstruct the images.
To implement this in practice, for each masked token in
coarse scale, we create the local window ˜f5×5 as described
in FLMM section and then project it to original image reso-
lution by ˜I10×10 = Linear(˜f5×5) to reconstruct the image.
In other words, we reconstruct the image using 10 × 10 im-
age windows for each coarse-level masked token. Thanks

1/4, F A

1/2.

Figure 3. Visualization of reconstructed images using MIM pretext
task. Input images are from [39].

to the low disparity in the selected dataset [39], the same
location of the feature maps for both images are used with
the FLMM layer to benefit from the cross-attention layer.
To supervise MIM, we use mean square error (MSE) be-
tween the target image and reconstructed image similar to
[34, 78]. A sample masked sample images and their recon-
struction results are shown in Fig. 3.

3.5. Data Augmentation

Due to the lack of urban visible-thermal datasets to be
used in image matching, we propose a simple but highly
effective image augmentation method to generate pseudo-
thermal images from visible images during the fine-tuning
stage. To create a pseudo-thermal image, first, we randomly
change the hue, saturation, and value intensities of the vis-
ible band RGB image. After converting the image to the
grayscale, we apply a modified version of the cosine trans-
formation [27, 83] to generate a variety of randomly gener-
ated images to represent thermal images with different in-
tensity differences. For the grayscale image Iij ∈ [0, 1] ,
the randomized cosine transformation is calculated by:

Ipseudo = Norm (cid:0)cos (cid:0) ¯w × (I − 0.5) + ¯θ(cid:1)(cid:1) , for

¯w = w0 + |α0| × wr,
¯θ = π/2 + α1 × θr,

(8)

where Norm stands for the min-max normalization of the
image between 0 and 1. α0 and α1 are random vari-
ables with Normal distribution. w0, wr and θr are hyper-
parameters chosen as 2π/3, π/2 and π/2 intuitively. We ad-
ditionally apply random Gaussian blur operation with ker-
nel size 5 × 5. Some generated pseudo-thermal image sam-
ples are shown in Fig. 4 together with real counterparts.
By practicing the proposed augmentation method to one of
the image pairs during fine-tuning, our network gains en-
durance against nonlinear intensity variations which is the
crucial part for visible-thermal image matching.

3.6. Supervision

Our loss function consists of three components which are
coarse-level matching loss, fine-level matching loss and
sub-pixel refinement loss.

TIRV s ble (gray)Masked ImageReconstructed Imagewhere λc, λf and λsub are hyperparameters chosen as 0.5,
0.3 and 104 respectively.

4. Proposed Dataset

To showcase the effectiveness of our method XoFTR, we
introduce METU-VisTIR, a novel dataset featuring thermal
and visible images captured across six diverse scenes with
ground-truth camera poses. Four of the scenes encompass
images captured under both cloudy and sunny conditions,
while the remaining two scenes exclusively feature cloudy
conditions. This diverse dataset facilitates the evaluation
of matching algorithms across various challenges, including
extreme viewpoint variations and weather-induced changes
in lighting and temperature.

We captured sequential images of the scenes using cam-
eras of DJI Mavic 3 Thermal drone whose thermal and
visible band cameras are positioned closely. The thermal
camera boasts a resolution of 640 × 512 pixels, a FOV of
61°, and operates within the wavelength range of 8-14 µm.
Meanwhile, the visible band RGB camera features a reso-
lution of 3840 × 2160 pixels and a FOV of 84°. Ground-
truth poses were recovered using offline systems such as
COLMAP [65, 67] and HLOC [62] methods with RGB im-
ages. Since the cameras are auto-focus, we obtained GT
camera parameters for both cameras using COLMAP in the
same modality, supplemented by distortion parameter esti-
mation using a calibration pattern. Although the auto-focus
nature of the cameras may result in slight imperfections in
the ground truth camera parameters, they are adequate for
the purpose of method evaluation. Some images from our
dataset are shown in Fig. 5.

We created two benchmark sets from the captured im-
ages, totaling 1382 and 1208 image pairs, labeled as cloudy-
cloudy and cloudy-sunny. The cloudy-cloudy set consists of
thermal and RGB image pairs with corresponding GT cam-
era poses, all captured under cloudy conditions. Conversely,
the cloudy-sunny set contains thermal and RGB image pairs
with GT poses, capturing one image in sunny and the other
in cloudy conditions.

Figure 4. Pseudo-thermal image samples generated with the pro-
posed augmentation method together with real counterparts.

Coarse-Level Matching Loss: To supervise the matching
probability matrices P 0 and P 1, we apply the Focal Loss
(FL) [48] following LoFTR [69] and AdaMatcher [38]:

(cid:16)

Lc =

F L(P 0, ˆP ) + F L(P 1, ˆP )

,

(9)

(cid:17)

where ˆP is coarse-level ground-truth matching matrix. We
obtain ground-truth coarse matches similar to LoFTR [69]
but without a mutual nearest neighbor constraint. For this
purpose, we create 2D position grids for each image at the
1/8 scale, and we project these grids to each other using
depth maps and camera poses. Then, we assign projected
grid points as positive matches using re-projection distances
allowing one-to-many and many-to-one assignments.

Fine-Level Matching Loss: Although we select only one
5×5 and ˜f B
point as a match from fine-level windows ˜f A
5×5,
˜i,˜j
we supervise all fine-level features correspondences in P
f .
We define fine-level matching loss as follows:

Lf =

1
|Mc|

(cid:88)

F L

(cid:16)

˜i,˜j
f , ˆP
P

˜i,˜j
f

(cid:17)

,

(˜i,˜j)∈Mc

(10)

where ˆP˜i,˜j is fine-level ground-truth matching matrix for
a coarse-level match (˜i, ˜j). ˆP˜i,˜j is calculated at 1/2 scale
similar to coarse-level ground-truth matching matrix with
an addition of mutual nearest neighbor constraint allowing
only one-to-one matches.

Sub-pixel Refinement Loss: Inspired by TopicFM+ [28],
we implemented the symmetric epipolar distance function
[31] to calculate the sub-pixel refinement loss. This ap-
proach eliminates the need for explicit ground-truth match-
ing pairs and enables us to supervise both matching coor-
dinates jointly. Given an estimated matching coordinate
pair (ˆxA, ˆxB) in normalized image coordinates (in homo-
geneous form), the sub-pixel refinement loss is defined as:
(cid:19)

(cid:18)

Lsub =

1
|Mc|

(cid:88)

∥ˆxT

AE ˆxB∥2

(ˆxA,ˆxB )

1
∥ET ˆxA∥2

0:2

+

1
∥E ˆxB∥2

0:2

,

(11)
where E is the ground-truth essential matrix obtained using
camera poses.
Overall Loss: Our total loss is calculated by:

Ltotal = λcLc + λf Lf + λsubLsub,

(12)

Figure 5. Visualization of some images from our dataset.

 RGBTIRPseudo-ThermalScene 1Scene 2Scene 3Scene 4Scene 5Scene 6RGBTIRRGBTIRCloudySunnyLoFTR

DKM

XoFTR (Ours)

Figure 6. Qualitative results for pose estimation. XoFTR (right column) is compared to DKM and LoFTR in METU-VisTIR dataset.
Only the inlier matches after RANSAC are shown, and matches with epipolar error below 5 × 10−4 are shown in green lines.

Category

Method

Detector-based

Detector-free

D2-Net [25]+NN
SP [20]+SuperGlue [63]
SP [20]+LightGlue [49]
ReDFeat [18]

LoFTR [69]
LoFTR-MTV [52]
ASpanFormer [14]
DKM [26]
XoFTR (Ours)

Pose estimation AUC

@5° @10° @20°

2.16
3.90
1.17
2.36

2.63
1.54
1.82
5.79
22.03

6.01
8.75
3.97
5.45

6.55
3.89
4.73
11.47
39.03

12.80
16.35
9.60
11.26

14.11
8.80
10.60
19.17
55.06

Category

Method

Detector-based

Detector-free

D2-Net [25]+NN
SP [20]+SuperGlue [63]
SP [20]+LightGlue [49]
ReDFeat [18]

LoFTR [69]
LoFTR-MTV [52]
ASpanFormer [14]
DKM [26]
XoFTR (Ours)

Pose estimation AUC

@5° @10° @20°

1.13
4.06
3.12
1.16

2.77
0.92
3.18
7.26
12.59

3.66
10.70
8.39
3.24

7.71
2.79
7.13
14.63
27.90

8.96
19.91
15.29
7.22

16.36
6.82
14.01
23.60
45.03

Table 2. Evaluation on METU-VisTIR cloudy-cloudy dataset.
Relative pose estimation results for visible-thermal image pairs
taken under cloudy weather conditions.

Table 3. Evaluation on METU-VisTIR cloudy-sunny dataset.
Relative pose estimation results for visible-thermal images taken
under the cloudy and the sunny weather conditions.

5. Experiments

5.1. Implementation Details

We pre-train our model on the KAIST Multispectral Pedes-
trian Detection [39] dataset, containing 95,000 visible-
thermal pairs from a moving vehicle, with a focus on the
top 640×480 region to avoid road-dominant lower parts.
We use Adam for pre-training with an initial learning rate
of 2.5 × 10−4 and a batch size of 2 for 9 epochs, taking
24 hours on 2 A5000 GPUs. For fine-tuning, we use the
MegaDepth [46] dataset with a 16 batch size at 640 × 640
resolution for padded images, employing Adam with a
2×10−3 learning rate, converging after 24 hours on 8 A100
GPUs. Augmentation is applied randomly to one of the im-
ages I A or I B. θc, θf thresholds: 0.3, 0.1 respectively.

5.2. Experiment 1: Relative Pose Estimation

Evaluation protocol: To evaluate our method with the
METU-VisTIR, following [69], we assess pose error us-
ing area under curve (AUC) at 5°, 10°, and 20° thresh-
olds, defined as the maximum angular deviation from GT

in rotation and translation. We employ RANSAC and a 1.5
threshold to solve for the essential matrix with predicted
matches, setting the longer image side to 640 pixels dur-
ing testing. Evaluations were independently conducted for
cloudy-cloudy and cloudy-sunny sets.

Compared methods: We compared our XoFTR with the
following publicly available methods: (1) Detector-based
methods including D2-Net [25], SuperGlue [63], Light-
Glue [49] and ReDFeat [18] , and (2) detector-free match-
ers including LoFTR [69], LoFTR-MTV [52], ASpan-
Former [14] and DKM [26]. LoFTR-MTV [52] is LoFTR
trained with aerial visible-TIR image pairs. Prior work
in multi-modal image matching often lack public code or
aren’t readily benchmarked as multi-modal baselines.

Results: As shown in Tab. 2 and 3, XoFTR outperforms
the other methods by a large margin in terms of relative pose
estimation, demonstrating XoFTR’s effectiveness. When
examining the LoFTR-MTV model trained on real aerial
thermal and visible band images, it becomes evident that
the proposed training approach is crucial for achieving ac-
curate matching in urban settings. When we compare Tab.

err_t: 9.29 °err_R: 16.06 °Precision(5.00e-04) (53.8%): 14/26err_t: 76.77 °err_R: 14.46 °Precision(5.00e-04) (49.0%): 289/590err_t: 7.16 °err_R: 8.85 °Precision(5.00e-04) (84.4%): 135/160err_t: 26.75 °err_R: 18.71 °Precision(5.00e-04) (60.0%): 12/20err_t: 32.69 °err_R: 15.66 °Precision(5.00e-04) (12.1%): 120/991err_t: 6.52 °err_R: 2.19 °Precision(5.00e-04) (98.0%): 148/151err_t: 20.76 °err_R: 7.11 °Precision(5.00e-04) (34.8%): 8/23err_t: 26.96 °err_R: 24.28 °Precision(5.00e-04) (71.9%): 1216/1692err_t: 2.31 °err_R: 0.74 °Precision(5.00e-04) (84.7%): 696/822Category

Method

Detector-based

Detector-free

D2-Net [25]+NN
SP [20]+SuperGlue [63]
SP [20]+LightGlue [49]
ReDFeat [18]

LoFTR [69]
LoFTR-MTV [52]
ASpanFormer [14]
DKM [26]
XoFTR (Ours)

Homography est. AUC

@5° @10° @20°

2.17
4.76
5.57
3.72

6.34
4.56
9.50
2.79
8.19

6.10
15.99
15.83
12.13

14.22
8.57
18.87
9.55
23.37

16.85
37.95
35.42
29.21

30.23
16.23
36.42
25.87
48.15

Method

Pose estimation AUC

@5° @10° @20°

11.81
(1) without pretraining
2.92
(2) without augmentation
9.95
(3) with only one-to-one assignment
6.31
(4) with coarse-to-fine module of LoFTR
12.31
(5) without SPRM
(6) without the second thresholding θf
11.58
(7) without the positional bias in FLMM 12.23
12.59
Full (XoFTR)

26.51
7.43
22.60
14.46
27.39
26.08
26.99
27.90

42.93
14.94
38.73
26.77
44.68
43.56
43.36
45.03

Table 4. Homography estimation on LGHD LWIR/RGB [2]
and FusionDN [82] datasets. The AUC of the corner error is
reported in percentage.

2 and 3, we observe a decrease in the performance of our
method due to the varying weather conditions. The qualita-
tive results in Fig. 6 support the quantitative results.

Table 5. Ablation study of XoFTR. All variants of XoFTR are
evaluated on METU-VisTIR cloud-sunny for pose estimation.

mance disparity between LoFTR and alternative approaches
widens as the correctness threshold increases. This exper-
iment confirms that our model performs well beyond our
dataset, demonstrating its success in various situations. For
qualitative comparison, see Fig. 7.

5.3. Experiment 2: Homography Estimation

5.4. Experiment 3: Ablation Study

Dataset: We utilized the LGHD LWIR/RGB [2] dataset
along with the RoadScene dataset from FusionDN [82],
which contains 221 pairs of aligned visible-infrared images
of road scenes with vehicles and pedestrians. The LGHD
LWIR/RGB dataset comprises 44 pairs of aligned visible-
thermal images of buildings. By merging these datasets, we
obtained a new dataset. For each image pair, we generated
5 different homographies to serve as ground truth (GT) and
applied them to the images, yielding a total of 1325 image
pairs. Generated GT homographies include random scaling
of [0.8, 1.2], random perspective distortion [−0.15, +0.15],
and random rotation [−15, +15] degrees.

Evaluation protocol: We used the same evaluation proto-
col that LoFTR uses for the HPatches [5] dataset, present-
ing results in terms of the area under the cumulative curve
(AUC) for corner error distances of 3, 5, and 10 pixels.

Results: Tab. 4 demonstrates that XoFTR surpasses other
baseline methods across for 10 and 20 pixel error thresholds
by a notable margin while Aspanformer [14] gets the best
result for the 5-pixel error threshold. Notably, the perfor-

Figure 7. The qualitative homography estimation results for
XoFTR and LoFTR [69].

We assess five different variants of XoFTR evaluated on
our METU-VisTIR cloudy-sunny dataset (Tab. 5). The re-
sults suggest that: (1) Training from scratch for only image
matching w/o pretext task yields an AUC drop as expected.
(2) Fine-tuning w/o augmentation leads to a significant drop
in AUC, showing the effectiveness of our proposed aug-
(3) Allowing only one-to-one assign-
mentation method.
ment in coarse matching as in LoFTR results in a consid-
erable drop in AUC, demonstrating the importance of one-
to-many assignment. (4) Replacing our FLLM and CLMM
with LoFTR’s coarse-to-fine module (with one-to-one as-
signment) leads to a serious drop in AUC, showing the ef-
fects of the methods we use when bringing coarse matches
to sub-pixel resolution. (5) Matching at the 1/2 scale w/o
SPRM yields an AUC drop due to imprecise matches. (6)
Removing the second thresholding (θf ), which filters low
confidence matches at 1/2 scale, lowers AUC. (7) Remov-
ing the absolute positional bias from FLMM results in a
drop in AUC.

Running Time On an A5000 GPU, XoFTR runs 116 ms
at 640 × 512 resolution while LoFTR [69] runs 102 ms:
One-to-many assignment increases the number of the coarse
matches leading to a small amount of process time increase.

6. Conclusion

We have introduced XoFTR as a novel pipeline for cross-
view visible-thermal image matching. Our two-stage ap-
proach significantly outperforms the compared methods on
several benchmarks. To better evaluate methods, we have
also introduced a novel challenging dataset.

Acknowledgements: This work is funded by ROKETSAN
Inc. The numerical calculations were partially performed at
T ¨UBITAK ULAKBIM, TRUBA.

XoFTRLoFTRReferences

[1] Florian Achermann, Andrey Kolobov, Debadeepta Dey,
Timo Hinzmann, Jen Jen Chung, Roland Siegwart, and
Nicholas Lawrance. Multipoint: Cross-spectral registration
In Conference on
of thermal and optical aerial imagery.
Robot Learning, pages 1746–1760. PMLR, 2021. 1, 2
[2] Cristhian Aguilera, Angel D. Sappa, and Ricardo Toledo.
Lghd: A feature descriptor for matching across non-linear
intensity variations. In Image Processing (ICIP), 2015 IEEE
International Conference on, page 5. IEEE, 2015. 8

[3] Moab Arar, Yiftach Ginger, Dov Danon, Amit H Bermano,
and Daniel Cohen-Or. Unsupervised multi-modal image
registration via geometry preserving image-to-image trans-
lation. In Proceedings of the IEEE/CVF conference on com-
puter vision and pattern recognition, pages 13410–13419,
2020. 2

[4] Roman Bachmann, David Mizrahi, Andrei Atanov, and Amir
Zamir. Multimae: Multi-modal multi-task masked autoen-
coders masked inputs multimae predictions target masked
inputs multimae predictions target masked inputs multimae
predictions target, 2023. 3

[5] Vassileios Balntas, Karel Lenc, Andrea Vedaldi, and Krys-
tian Mikolajczyk. Hpatches: A benchmark and evaluation of
handcrafted and learned local descriptors. In CVPR, 2017. 8
[6] Hangbo Bao, Li Dong, Songhao Piao, and Furu Wei. Beit:
In ICLR 2022 -
Bert pre-training of image transformers.
10th International Conference on Learning Representations,
2022. 2, 5

[7] Elad Ben Baruch and Yosi Keller. Multimodal matching us-
ing a hybrid convolutional neural network. PhD thesis, Ben-
Gurion University of the Negev, 2018. 2

[8] Elad Ben Baruch and Yosi Keller. Joint detection and match-
ing of feature points in multimodal images. IEEE Transac-
tions on Pattern Analysis and Machine Intelligence, 44(10):
6585–6593, 2021. 1

[9] Herbert Bay, Tinne Tuytelaars, and Luc Van Gool. Surf:
In Computer Vision–ECCV
Speeded up robust features.
2006: 9th European Conference on Computer Vision, Graz,
Austria, May 7-13, 2006. Proceedings, Part I 9, pages 404–
417. Springer, 2006. 2

[10] Guillaume-Alexandre Bilodeau, Atousa Torabi, and Franc¸ois
Morin. Visible and infrared image registration using trajec-
tories and composite foreground images. Image and Vision
Computing, 29(1):41–50, 2011. 1, 2

[11] Samarth Brahmbhatt, Jinwei Gu, Kihwan Kim, James Hays,
and Jan Kautz. Geometry-aware learning of maps for cam-
era localization. In Proceedings of the IEEE conference on
computer vision and pattern recognition, pages 2616–2625,
2018. 1

[12] Michael Calonder, Vincent Lepetit, Christoph Strecha, and
Pascal Fua. Brief: Binary robust independent elementary
features. In Computer Vision–ECCV 2010: 11th European
Conference on Computer Vision, Heraklion, Crete, Greece,
September 5-11, 2010, Proceedings, Part IV 11, pages 778–
792. Springer, 2010. 2

[13] Mathilde Caron, Hugo Touvron, Ishan Misra, Herv´e J´egou,
Julien Mairal, Piotr Bojanowski, and Armand Joulin. Emerg-

ing properties in self-supervised vision transformers. In Pro-
ceedings of the IEEE/CVF international conference on com-
puter vision, pages 9650–9660, 2021. 2

[14] Hongkai Chen, Zixin Luo, Lei Zhou, Yurun Tian, Ming-
min Zhen, Tian Fang, David Mckinnon, Yanghai Tsin, and
Long Quan. Aspanformer: Detector-free image matching
with adaptive span transformer. In European Conference on
Computer Vision, pages 20–36. Springer, 2022. 1, 2, 7, 8
[15] Jiaxuan Chen, Xiaoxian Chen, Shuang Chen, Yuyan Liu, Yu-
jing Rao, Yang Yang, Haifeng Wang, and Dan Wu. Shape-
former: Bridging cnn and transformer via shapeconv for
multimodal image matching. Information Fusion, 91:445–
457, 2023. 1, 2

[16] Yuxing Chen, Maofan Zhao, and Lorenzo Bruzzone. Incom-
plete multimodal learning for remote sensing data fusion.
arXiv preprint arXiv:2304.11381, 2023. 3

[17] Song Cui, Ailong Ma, Yuting Wan, Yanfei Zhong, Bin
Luo, and Miaozhong Xu. Cross-modality image matching
network with modality-invariant feature representation for
airborne-ground thermal infrared and visible datasets. IEEE
Transactions on Geoscience and Remote Sensing, 60:1–14,
2021. 1, 2

[18] Yuxin Deng and Jiayi Ma. Redfeat: Recoupling detection
and description for multimodal feature learning. IEEE Trans-
actions on Image Processing, 32:591–602, 2022. 2, 7, 8
[19] Bhavesh Deshpande, Sourabh Hanamsheth, Yawen Lu, and
Guoyu Lu. Matching as color images: Thermal image lo-
cal feature detection and description. In ICASSP 2021-2021
IEEE International Conference on Acoustics, Speech and
Signal Processing (ICASSP), pages 1905–1909. IEEE, 2021.
1, 3

[20] Daniel DeTone, Tomasz Malisiewicz, and Andrew Rabi-
novich. Superpoint: Self-supervised interest point detection
and description. In Proceedings of the IEEE conference on
computer vision and pattern recognition workshops, pages
224–236, 2018. 2, 7, 8

[21] Chaitanya Devaguptapu, Ninad Akolekar, Manuj M.
Sharma, and Vineeth N. Balasubramanian. Borrow from
anywhere: Pseudo multi-modal object detection in ther-
mal imagery. IEEE Computer Society Conference on Com-
puter Vision and Pattern Recognition Workshops, 2019-June,
2019. 3

[22] Jacob Devlin, Ming-Wei Chang, Kenton Lee, and Kristina
Pre-training of deep bidirectional
arXiv preprint

Toutanova.
transformers for language understanding.
arXiv:1810.04805, 2018. 2

Bert:

[23] Yide Di, Yun Liao, Kaijun Zhu, Hao Zhou, Yijia Zhang,
Qing Duan, Junhui Liu, and Mingyu Lu. Mivi: Multi-stage
feature matching for infrared and visible image. The Visual
Computer, pages 1–13, 2023. 2

[24] Elan Dubrofsky. Homography estimation. Diplomov´a pr´ace.

Vancouver: Univerzita Britsk´e Kolumbie, 5, 2009. 1

[25] Mihai Dusmanu, Ignacio Rocco, Tomas Pajdla, Marc Polle-
feys, Josef Sivic, Akihiko Torii, and Torsten Sattler. D2-
net: A trainable cnn for joint description and detection of
local features. In Proceedings of the ieee/cvf conference on
computer vision and pattern recognition, pages 8092–8101,
2019. 2, 7, 8

[26] Johan Edstedt, Ioannis Athanasiadis, M˚arten Wadenb¨ack,
and Michael Felsberg. Dkm: Dense kernelized feature
In Proceedings of the
matching for geometry estimation.
IEEE/CVF Conference on Computer Vision and Pattern
Recognition, pages 17765–17775, 2023. 2, 7, 8

[27] C. Fookes, A. Maeder, S. Sridharan, and J. Cook. Multi-
spectral stereo image matching using mutual information.
In Proceedings. 2nd International Symposium on 3D Data
Processing, Visualization and Transmission, 2004. 3DPVT
2004., pages 961–968, 2004. 2, 3, 5

[28] Khang Truong Giang, Soohwan Song, and Sungho Jo. Top-
icfm+: Boosting accuracy and efficiency of topic-assisted
feature matching, 2023. 6

[29] Jungong Han, Eric J Pauwels, and Paul De Zeeuw. Visible
and infrared image registration in man-made environments
employing hybrid visual features. Pattern Recognition Let-
ters, 34(1):42–51, 2013. 1, 2

[30] Junlin Han, Mehrdad Shoeiby, Lars Petersson, and Moham-
mad Ali Armin. Dual contrastive learning for unsupervised
image-to-image translation. In Proceedings of the IEEE/CVF
Conference on Computer Vision and Pattern Recognition
Workshops, 2021. 3

[31] Richard Hartley and Andrew Zisserman. Multiple view ge-
ometry in computer vision. Cambridge university press,
2003. 6

[32] Ali Hatamizadeh, Greg Heinrich, Hongxu Yin, Andrew Tao,
Jose M Alvarez, Jan Kautz, and Pavlo Molchanov. Fastervit:
Fast vision transformers with hierarchical attention. arXiv
preprint arXiv:2306.06189, 2023. 5

[33] Kaiming He, Xiangyu Zhang, Shaoqing Ren, and Jian Sun.
Deep residual learning for image recognition. In Proceed-
ings of the IEEE conference on computer vision and pattern
recognition, pages 770–778, 2016. 3

[34] Kaiming He, Xinlei Chen, Saining Xie, Yanghao Li, Piotr
Dollar, and Ross Girshick. Masked autoencoders are scal-
able vision learners. In Proceedings of the IEEE Computer
Society Conference on Computer Vision and Pattern Recog-
nition, 2022. 2, 5

[35] Zhuolu Hou, Yuxuan Liu, and Li Zhang. Pos-gift: A geomet-
ric and intensity-invariant feature transformation for multi-
modal images. Information Fusion, 102:102027, 2024. 1

[36] Tomislav Hrka´c, Zoran Kalafati´c,

and Josip Krapac.
Infrared-visual image registration based on corners and haus-
dorff distance. In Image Analysis: 15th Scandinavian Con-
ference, SCIA 2007, Aalborg, Denmark, June 10-14, 2007
15, pages 383–392. Springer, 2007. 2

[37] Maoqing Hu, Bin Sun, Xudong Kang, and Shutao Li. Mul-
tiscale structural feature transform for multi-modal image
matching. Information Fusion, 95:341–354, 2023. 1
[38] Dihe Huang, Ying Chen, Yong Liu, Jianlin Liu, Shang
Xu, Wenlong Wu, Yikang Ding, Fan Tang, and Chengjie
Wang. Adaptive assignment for geometry aware local fea-
ture matching. In Proceedings of the IEEE/CVF Conference
on Computer Vision and Pattern Recognition, pages 5425–
5434, 2023. 1, 2, 3, 6

[39] Soonmin Hwang, Jaesik Park, Namil Kim, Yukyung Choi,
and In So Kweon. Multispectral pedestrian detection:

In Proceedings of the
Benchmark dataset and baseline.
IEEE conference on computer vision and pattern recogni-
tion, pages 1037–1045, 2015. 5, 7

[40] Xingyu Jiang, Jiayi Ma, Guobao Xiao, Zhenfeng Shao, and
Xiaojie Guo. A review of multimodal image matching:
Information Fusion, 73:22–71,
Methods and applications.
2021. 1

[41] Angelos Katharopoulos, Apoorv Vyas, Nikolaos Pappas, and
Franc¸ois Fleuret. Transformers are rnns: Fast autoregressive
transformers with linear attention. In International confer-
ence on machine learning, pages 5156–5165. PMLR, 2020.
3

[42] Vladimir V. Kniaz, Vladimir A. Knyaz, Jiˇr´ı Hlad˚uvka, Wal-
ter G. Kropatsch, and Vladimir A. Mizginov. ThermalGAN:
Multimodal Color-to-Thermal Image Translation for Person
Re-Identification in Multispectral Dataset. In Computer Vi-
sion – ECCV 2018 Workshops. Springer International Pub-
lishing, 2018. 3

[43] Dong-Guw Lee, Myung-Hwan Jeon, Younggun Cho, and
Ayoung Kim. Edge-guided multi-domain rgb-to-tir image
translation for training vision tasks with challenging labels.
In 2023 IEEE International Conference on Robotics and Au-
tomation (ICRA), pages 8291–8298. IEEE, 2023. 3

[44] Hsin Ying Lee, Hung Yu Tseng, Qi Mao, Jia Bin Huang,
Yu Ding Lu, Maneesh Singh, and Ming Hsuan Yang. Drit++:
Diverse image-to-image translation via disentangled repre-
sentations. International Journal of Computer Vision, 128,
2020. 3

[45] Jiayuan Li, Qingwu Hu, and Mingyao Ai. Rift: Multi-modal
image matching based on radiation-variation insensitive fea-
ture transform. IEEE Transactions on Image Processing, 29:
3296–3310, 2019. 1

[46] Zhengqi Li and Noah Snavely. Megadepth: Learning single-
In Proceed-
view depth prediction from internet photos.
ings of the IEEE conference on computer vision and pattern
recognition, pages 2041–2050, 2018. 1, 7

[47] Zhao-Liang Li, Hua Wu, Ning Wang, Shi Qiu, Jos´e A So-
brino, Zhengming Wan, Bo-Hui Tang, and Guangjian Yan.
Land surface emissivity retrieval from satellite data. Inter-
national Journal of Remote Sensing, 34(9-10):3084–3127,
2013. 1

[48] Tsung-Yi Lin, Priya Goyal, Ross Girshick, Kaiming He, and
Piotr Doll´ar. Focal loss for dense object detection. In Pro-
ceedings of the IEEE international conference on computer
vision, pages 2980–2988, 2017. 6

[49] Philipp Lindenberger, Paul-Edouard Sarlin, and Marc Polle-
feys. Lightglue: Local feature matching at light speed. In
Proceedings of the IEEE/CVF International Conference on
Computer Vision, pages 17627–17638, 2023. 1, 2, 4, 7, 8
[50] Xiangzeng Liu, Yunfeng Ai, Bin Tian, and Dongpu Cao. Ro-
bust and fast registration of infrared and visible images for
electro-optical pod. IEEE Transactions on Industrial Elec-
tronics, 66(2):1335–1344, 2018. 2

[51] Xiangzeng Liu, Yunfeng Ai, Juli Zhang, and Zhuping Wang.
A novel affine and contrast invariant descriptor for infrared
and visible image registration. Remote Sensing, 10(4):658,
2018. 2

[52] Yuxiang Liu, Yu Liu, Shen Yan, Chen Chen, Jikun Zhong,
Yang Peng, and Maojun Zhang. A multi-view thermal–
visible image dataset for cross-spectral matching. Remote
Sensing, 15(1):174, 2022. 7, 8

[53] Ze Liu, Han Hu, Yutong Lin, Zhuliang Yao, Zhenda Xie,
Yixuan Wei, Jia Ning, Yue Cao, Zheng Zhang, Li Dong,
Furu Wei, and Baining Guo. Swin transformer v2: Scaling
up capacity and resolution. In International Conference on
Computer Vision and Pattern Recognition (CVPR), 2022. 5
[54] David G Lowe. Distinctive image features from scale-
International journal of computer vi-

invariant keypoints.
sion, 60:91–110, 2004. 2

[55] Aviad Moreshet and Yosi Keller. Attention-based multi-
modal image matching. Computer Vision and Image Un-
derstanding, page 103949, 2024. 1, 2

[56] Taesung Park, Alexei A. Efros, Richard Zhang, and Jun-
Yan Zhu. Contrastive learning for unpaired image-to-image
In European Conference on Computer Vision,
translation.
2020. 3

[57] Deepak Pathak, Philipp Krahenbuhl, Jeff Donahue, Trevor
Darrell, and Alexei A Efros. Context encoders: Feature
In Proceedings of the IEEE con-
learning by inpainting.
ference on computer vision and pattern recognition, pages
2536–2544, 2016. 2

[58] Alec Radford, Karthik Narasimhan, Tim Salimans, Ilya
Sutskever, et al. Improving language understanding by gen-
erative pre-training. OpenAI, 2018. 2

[59] Jerome Revaud, Cesar De Souza, Martin Humenberger, and
Philippe Weinzaepfel. R2d2: Reliable and repeatable detec-
tor and descriptor. Advances in neural information process-
ing systems, 32, 2019. 2

[60] Ignacio Rocco, Mircea Cimpoi, Relja Arandjelovi´c, Akihiko
Torii, Tomas Pajdla, and Josef Sivic. Neighbourhood con-
sensus networks. Advances in neural information processing
systems, 31, 2018. 2

[61] Ethan Rublee, Vincent Rabaud, Kurt Konolige, and Gary
Bradski. Orb: An efficient alternative to sift or surf. In 2011
International conference on computer vision, pages 2564–
2571. Ieee, 2011. 2

[62] Paul-Edouard Sarlin, Cesar Cadena, Roland Siegwart, and
Marcin Dymczyk. From coarse to fine: Robust hierarchical
localization at large scale. In CVPR, 2019. 6

[63] Paul-Edouard Sarlin, Daniel DeTone, Tomasz Malisiewicz,
and Andrew Rabinovich.
Superglue: Learning feature
In Proceedings of
matching with graph neural networks.
the IEEE/CVF conference on computer vision and pattern
recognition, pages 4938–4947, 2020. 2, 7, 8

[64] Torsten Sattler, Will Maddern, Carl Toft, Akihiko Torii,
Lars Hammarstrand, Erik Stenborg, Daniel Safari, Masatoshi
Okutomi, Marc Pollefeys, Josef Sivic, et al. Benchmarking
6dof outdoor visual localization in changing conditions. In
Proceedings of the IEEE conference on computer vision and
pattern recognition, pages 8601–8610, 2018. 1

[65] Johannes Lutz Sch¨onberger and Jan-Michael Frahm.
In Conference on Com-

Structure-from-motion revisited.
puter Vision and Pattern Recognition (CVPR), 2016. 6

[66] Johannes L Schonberger and Jan-Michael Frahm. Structure-
In Proceedings of the IEEE con-
from-motion revisited.
ference on computer vision and pattern recognition, pages
4104–4113, 2016. 1

[67] Johannes Lutz Sch¨onberger, Enliang Zheng, Marc Pollefeys,
and Jan-Michael Frahm. Pixelwise view selection for un-
In European Conference on
structured multi-view stereo.
Computer Vision (ECCV), 2016. 6

[68] Ukcheol Shin, Kyunghyun Lee, and In So Kweon. Comple-
mentary random masking for rgb-thermal semantic segmen-
tation, 2023. 3

[69] Jiaming Sun, Zehong Shen, Yuang Wang, Hujun Bao, and
Xiaowei Zhou. Loftr: Detector-free local feature matching
In Proceedings of the IEEE/CVF con-
with transformers.
ference on computer vision and pattern recognition, pages
8922–8931, 2021. 1, 2, 3, 6, 7, 8

[70] Yurun Tian, Bin Fan, and Fuchao Wu. L2-net: Deep learn-
ing of discriminative patch descriptor in euclidean space. In
Proceedings of the IEEE conference on computer vision and
pattern recognition, pages 661–669, 2017. 2

[71] Fabio Tosi, Pierluigi Zama Ramirez, Matteo Poggi, Samuele
Salti, Stefano Mattoccia, and Luigi Di Stefano.
Rgb-
multispectral matching: Dataset,
learning methodology,
In Proceedings of the IEEE/CVF Conference
evaluation.
on Computer Vision and Pattern Recognition, pages 15958–
15968, 2022. 1

[72] Prune Truong, Martin Danelljan, Luc V Gool, and Radu
Timofte. Gocor: Bringing globally optimized correspon-
dence volumes into your neural network. Advances in Neural
Information Processing Systems, 33:14278–14290, 2020. 2
[73] Prune Truong, Martin Danelljan, and Radu Timofte. Glu-
net: Global-local universal network for dense flow and corre-
spondences. In Proceedings of the IEEE/CVF conference on
computer vision and pattern recognition, pages 6258–6268,
2020. 2

[74] Ashish Vaswani, Noam Shazeer, Niki Parmar, Jakob Uszko-
reit, Llion Jones, Aidan N Gomez, Łukasz Kaiser, and Illia
Polosukhin. Attention is all you need. Advances in neural
information processing systems, 30, 2017. 4

[75] Pascal Vincent, Hugo Larochelle, Isabelle Lajoie, Yoshua
Bengio, and Pierre Antoine Manzagol. Stacked denoising
autoencoders: Learning useful representations in a deep net-
work with a local denoising criterion. Journal of Machine
Learning Research, 11, 2010. 2

[76] Lan Wang, Chenqiang Gao, Yue Zhao, Tiecheng Song, and
Qi Feng. Infrared and visible image registration using trans-
former adversarial network. In 2018 25th IEEE International
Conference on Image Processing (ICIP), pages 1248–1252.
IEEE, 2018. 2

[77] Phil Wang.

Bidirectional cross attention.

https :
/ / github . com / lucidrains / bidirectional -
cross-attention, 2022. 4

[78] Sanghyun Woo, Shoubhik Debnath, Ronghang Hu, Xinlei
Chen, Zhuang Liu, In So Kweon, and Saining Xie. Con-
vnext v2: Co-designing and scaling convnets with masked
autoencoders. In Proceedings of the IEEE/CVF Conference
on Computer Vision and Pattern Recognition, pages 16133–
16142, 2023. 5

[79] Tao Xie, Kun Dai, Ke Wang, Ruifeng Li, and Lijun Zhao.
Deepmatcher: a deep transformer-based network for robust
and accurate local feature matching. Expert Systems with
Applications, 237:121361, 2024. 5

[80] Yutong Xie, Jianpeng Zhang, Chunhua Shen, and Yong Xia.
Cotr: Efficiently bridging cnn and transformer for 3d medi-
cal image segmentation. In Medical Image Computing and
Computer Assisted Intervention–MICCAI 2021: 24th Inter-
national Conference, Strasbourg, France, September 27–
October 1, 2021, Proceedings, Part III 24, pages 171–180.
Springer, 2021. 2

[81] Zhenda Xie, Zheng Zhang, Yue Cao, Yutong Lin, Jianmin
Bao, Zhuliang Yao, Qi Dai, and Han Hu. Simmim: a simple
framework for masked image modeling. In Proceedings of
the IEEE Computer Society Conference on Computer Vision
and Pattern Recognition, 2022. 2, 5

[82] Han Xu, Jiayi Ma, Zhuliang Le, Junjun Jiang, and Xiaojie
Guo. Fusiondn: A unified densely connected network for
In Proceedings of the AAAI conference on
image fusion.
artificial intelligence, pages 12484–12491, 2020. 8

[83] Mustafa Yaman and Sinan Kalkan. An iterative adaptive
multi-modal stereo-vision method using mutual information.
Journal of Visual Communication and Image Representation,
26:115–131, 2015. 2, 3, 5

[84] Kwang Moo Yi, Eduard Trulls, Vincent Lepetit, and Pascal
In Com-
Fua. Lift: Learned invariant feature transform.
puter Vision–ECCV 2016: 14th European Conference, Am-
sterdam, The Netherlands, October 11-14, 2016, Proceed-
ings, Part VI 14, pages 467–483. Springer, 2016. 2

[85] Lichao Zhang, Abel Gonzalez-Garcia, Joost Van De Weijer,
Martin Danelljan, and Fahad Shahbaz Khan. Synthetic data
IEEE
generation for end-to-end thermal infrared tracking.
Transactions on Image Processing, 28, 2019. 3

[86] Jinghao Zhou, Chen Wei, Huiyu Wang, Wei Shen, Cihang
Image bert pre-
In ICLR 2022 - 10th Inter-

Xie, Alan Yuille, and Tao Kong.
training with online tokenizer.
national Conference on Learning Representations, 2022. 2

Ibot:

[87] Qunjie Zhou, Torsten Sattler,

and Laura Leal-Taixe.
Patch2pix: Epipolar-guided pixel-level correspondences. In
Proceedings of the IEEE/CVF conference on computer vi-
sion and pattern recognition, pages 4669–4678, 2021. 2
[88] Zexian Zhou and Xiaojing Liu. Masked autoencoders in
IEEE Access,

computer vision: A comprehensive survey.
11:113560–113579, 2023. 2

[89] Shengjie Zhu and Xiaoming Liu. Pmatch: Paired masked
image modeling for dense geometric matching. In Proceed-
ings of the IEEE/CVF Conference on Computer Vision and
Pattern Recognition, pages 21909–21918, 2023. 1, 2, 3, 5
[90] Mehmet Akif ¨Ozkano˘glu and Sedat Ozer. Infragan: A gan ar-
chitecture to transfer visible images to infrared domain. Pat-
tern Recognition Letters, 155, 2022. 3

