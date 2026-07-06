4
2
0
2

y
a
M
7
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
3
2
8
6
1
.
5
0
4
2
:
v
i
X
r
a

Unified Editing of Panorama, 3D Scenes, and Videos
Through Disentangled Self-Attention Injection

Gihyun Kwon2,

Jangho Park3,
Kim Jaechul Graduate School of AI1, Department of Bio and Brain Engineering2,
Robotics Program3, KAIST
{cyclomon,jhq1234,jong.ye}@kaist.ac.kr

Jong Chul Ye1,2,3

Abstract

While text-to-image models have achieved impressive capabilities in image gen-
eration and editing, their application across various modalities often necessitates
training separate models. Inspired by existing method of single image editing
with self attention injection and video editing with shared attention, we propose a
novel unified editing framework that combines the strengths of both approaches by
utilizing only a basic 2D image text-to-image (T2I) diffusion model. Specifically,
we design a sampling method that facilitates editing consecutive images while
maintaining semantic consistency utilizing shared self-attention features during
both reference and consecutive image sampling processes. Experimental results
confirm that our method enables editing across diverse modalities including 3D
scenes, videos, and panorama images.

1

Introduction

Recent text-to-image (T2I) models have demonstrated impressive image generation capabilities,
and their applications have been extended to editing attributes or textures of real images [1, 2, 3].
Additionally, there have been efforts to extend diffusion models beyond the 2D image domain,
including 3D scene or object generation [4, 5] and text-to-video generation [6, 7, 8]. Despite these
advancements, applying diffusion models to different modalities requires training separate models for
each modality. These fragmented models result in increased difficulty in attribute editing and higher
resource consumption. To address these challenges, we propose a novel editing method that enables
unified editing across all modalities using only a basic 2D image text-to-image diffusion model.

Our approach leverages the inherent sequential nature of images in different modalities: 3D scenes
reconstructed from multi-view images, videos comprised of frames, and high-resolution panoramas
stitched from sub-images. Drawing inspiration from existing methods such as self-attention injection
(PNP)[1] for single image editing and shared attention for video editing (Pix2Vid)[9], we introduce a
unified editing framework. This framework incorporates the strengths of both approaches, facilitating
editing of consecutive images while ensuring semantic consistency across the images.

More specifically, as illustrated in Figure 1(a), PNP diffusion method leverages self-attention features
extracted during the inversion step to maintain the structural information of the source image while
editing targeted attributes. The resnet feature, query feature, and key feature of self-attention layer
are injected during the sampling stage, enabling a disentangled editing approach. In Pix2Vid of
Figure 1(b), the method try to edit videos using only 2D image diffusion. During the sampling stage,
self-attention’s key and value features are shared between two sampling paths. This ensures that both
outputs share the same context, resulting in consistent edits across the video frames.

Our framework combines the strengths of both existing methods to achieve unified editing across
modalities. As depicted in Figure 1(c), we employ two parallel paths: disentangled editing on

Preprint. Under review.

 
 
 
 
 
 
Figure 1: Method Overview. (a) Plug-and-play diffusion [1] single image editing. The method inject
resnet, query, key features during sampling process for disentangled image editing. (b) Pix2Vid [9]
proposes to propagate context from one sampling path to consequent sampling with injecting key
and value features. (c) Our proposed method apply DDIM inversion to series of images to obtain
the initial noise. During inversion, we extracted the resnet and self-attention features from Diffusion
U-Net. Starting from initial inverted noise, we sample the outputs with feature injection. We inject
inverted resnet and self-attention features to image editing path. For consistent editing, we propagate
key and value features of edited sample to consequent sampling path. Our method enable editing on
various modalities including 3D scene, panorama, and video.

reference image using inverted self-attention features and context transfer using shared self-attention
features. The unified framework of editing and context transfer simultaneously ensures superior
editing performance and cross-image consistency. To further enhance performance, we introduce a
scheduling mechanism that dynamically adjusts the injection strength based on the timestep.

Our main contributions are as follows:

• We propose a novel unified editing method that enables seamless editing across panorama
images, videos, and 3D scenes only using a single 2D image text-to-image diffusion model.
• We design a simple and powerful training-free sampling method for achieving both of
disentangled editing and cross-image context consistency with unified framework of single-
image editing and sequential image editing methods.

• Our method can be easily extended to various applications such as editing with custom

concept and localized editing.

2 Related Works

2D Image Editing. The development of diffusion models has revolutionized real image editing
techniques. Early approaches focused on text-guided image style transfer and attribute editing using
CLIP models and unconditional diffusion models [10, 11, 12]. As text-to-image diffusion models
advance, various editing techniques have been developed, particularly based on the open-source
Stable Diffusion model [13]. These include image translation [1], attention-based editing [1, 3], and
guided sampling-based editing [14]. Additionally, several researches explored methods [15, 16, 17]
for editing and generating large images beyond fixed resolutions.

3D Editing. Pre-trained NeRF [18] models are often used for editing 3D scenes and objects. Early
methods [19, 20, 21] applied CLIP [22] models for text-guided editing of NeRF attributes or styles,
but these were limited by CLIP’s performance. Recently, several approaches [23, 24, 25, 15] tried
to transfer the generative prior of diffusion models to NeRF using Score Distillation Sampling
(SDS) [4] and its variations. However, SDS sampling methods face limitations in stability and
overall performance compared to diffusion model reverse sampling. Recently, more advanced 3D
reconstruction method of Gaussian splatting [26] enabled faster and stable reconstruction, also
contributed to the improvement of editing performance [27].

Video Editing. Early video editing approaches adapted 2D text-to-image diffusion models by
adding temporal attention layers [28], enabling continuous editing without requiring large video

2

data. However, these methods were limited by the lack of video generative priors. To address
this, researchers have trained text-to-video models on large video datasets, achieving remarkable
performance [8, 6, 7]. Various video editing methods [29, 30] leveraged these text-to-video models
with modifying the attention architecture to transfer the motion from source to output videos. However,
video diffusion models also have limitation as it require significant computational resources. To
overcome this limitation, several methods [31, 9] proposed to use attention feature modifications in
2D diffusion model sampling for editing sequential video frames. These methods achieve comparable
performance to video diffusion models but some methods still require substantial resources for
gradient computation or suffer from limited editing performance.

3 Method

In our approach, we propose an improved method by amalgamating single image editing method using
self-attention injection (PNP) and sequential video editing method using shared attention framework
(Pix2Vid) in order to leverage two advantages of superior single-image editing performance with
consistent generation performance of video editing method. This combined approach enhances
overall editing performance and maintains consistency across sequential images, making it applicable
to editing 3D, video, and panorama images.

3.1 Key Idea

We first assume that there already exists a series of images I1, I2, ...IN to be edited. These images
can be frame images extracted from a video or multi-view images with known view direction and
camera parameters for 3D scene data. For panorama image editing, a high-resolution real image is
cropped into multiple images with a lower resolution (e.g., 512x512). Our goal is to semantically
edit all these images so that they align with a given target text ttrg. At the same time, we aim to
sample the images to ensure that the context, such as color and texture, is consistent between the
output images. To achieve this, we will set one image from the series of images as a reference Iref
and propagate the editing process of this image to the other images.

The U-Net architecture of text-to-image diffusion models consists of residual networks, self-attention,
and cross-attention. As revealed in the previous studies [1], the self-attention layer’s query and key
features are known to determine the overall structure and form of the image. Additionally, residual
layer features, especially features in low-resolution layers, have been shown in previous studies to
contain implicit information that determines the overall appearance of the image. Therefore, as shown
in Figure 1(a), the method proposed to extract self-attention and resnet features from DDIM inversion
path then injected the corresponding features during sampling in order to edit the disentangled
attribute without harming the structure of source images.

Based on this information, the previous study of Pix2Vid [9] (Figure 1(b)) has proposed a method to
maintain context by using shared key and value feature from the self-attention layer in sampling paths.
This method gives inspiration that key and value feature contains overall context of images. To address
this, we devised a sampling method that performs editing and context preservation simultaneously by
unifying the characteristics of the self-attention layer that have already been revealed.

Specifically, for reference image editing, we employ the PNP diffusion technique to inject only
resnet, query, and key features. This approach preserves the structural information of original image
while achieving text-guided image editing performance. Simultaneously, during sequential image
sampling, we utilize key and value features shared with the reference editing process to maintain
context consistency. Additionally, we share the resnet feature to further ensure context preservation
across images. More technical details are as follows.

3.2 Algorithmic Details

Inversion and Feature Extraction. First, we send the reference image Iref and the ith image in
the series Ii to the noisy latent space through DDIM Inversion [32]. In this process, we extract the
intermediate layer features of the diffusion U-net ϵθ.

Specifically, as shown in Figure 1(c), during the sampling step t, for the reference image we extract
the l-th layer resnet feature f l,t
ref of the

ref , and self-attention layer query and key features Ql,t

ref , Kl,t

3

reference image Iref , which is calculated as:

i

ref

Ql,t

ref , Kl,t

ref into f l,t

ref , and Ql,t

ref = W qf l,t

ref = W kf l,t

i , l is set as U-Net upsample layers l = [4, 7, 9], and for f l,t

ref , Kl,t
where W q, W k are weight parameters for projecting features to self attention. Similarly, for the ith
image in the series Ii, the intermediate feature f l,t
are similarly extracted, from which we can obtain
i
corresponding features Ql,t
i with replacing f l,t
. Following the settings from previous
work[1], in Ql,t
ref , we
set l = 4 which is the lowest resolution of upsample layers. In order to prevent confusion, we notate
the ‘inverted’ features in this step as ˆfref , ˆQref , ˆKref , ˆQi
Disentangled self-attention Injection. Starting from the noisy latent zT
i obtained from the
previous inversion processes of Iref and Ii, respectively, we begin reverse diffusion process. During
the sampling process, we aim to inject the features obtained in the previous steps appropriately to
achieve image editing while maintaining the structure of the reference image, and to propagate this
editing path to other frames. The editing process of the reference image is inspired by plug-and-play
diffusion features [1], which is to inject the residual layer features and self-attention query, key
features during reverse sampling. In this way, we can perform disentangled sampling for the target
text while maintaining the core structure information of the reference image.

ref , zT

ref , t, c; [ ˆQref , ˆKref , Vref , ˆfref ]),

In the reverse sampling process using diffusion U-net ϵθ, we inject the obtained self-attention and
resnet features as shown in Figure 1(c). In the editing path for the reference image Iref , the noise
prediction output of the U-Net is defined as follows:
ref = ϵθ(zt
ϵt

(1)
where c is the text condition, Vref is value feature calculated from current resnet feature. In this
process, query and key features from DDIM inversion ˆQref , ˆKref maintain the structure information
of the reference image Iref in the editing process starting from zref , and also injected residual layer
feature ˆfref prevents the semantic from changing excessively in the editing process.
To transfer the context information of the reference image to the sequential images Ii, we passed the
key and value features ˆKref , ˆVref from the reference image sampling process to the generation path
of Ii, and also passed the resnet feature ˆfref . However, injecting the above features may transfer
excessive information about the reference Iref , and the structure information of the original image Ii
is lost. To prevent this, we injected the query feature ˆQi obtained from the inversion process of the
image so that it can harness the structural information of Ii (see Figure 1(c) bottom). This leads to
the following:

i = ϵθ(zt
ϵt

i , t, c; [ ˆQi, ˆKref , Vref , ˆfref ]).

(2)

Injection Scheduling. The use of feature injection as described above enables consistent image
editing, but we found that the fidelity of the generated images is significantly reduced when it is
applied to the entire timesteps. Since our framework separates the editing strength and context transfer
components, we were able to generate high-quality images by varying the amount of self-attention
injection according to the timesteps, thereby controlling the editing strength. Additionally, this
timestep-variant injection strategy is essential because the degree of consistency required varies
depending on the modality.

Thus, we define tedit as the step that is involved in editing, and tcontext as the step that is involved in
context consistency. During the timestep tedit < t < T , the sampling step should consider both of
structure-maintained editing and context consistency. Therefore, we use noise estimation with above
attention injected network of Eq. equation 1,equation 2. After tedit, the editing-related branch does
not need to be used during the sampling process. Therefore, instead of using the features, ˆQref , ˆKref ,
ˆfref and ˆQi, extracted from the inversion step that were used to maintain the structure, we pass K,
V , and f calculated from the reference path itself to maintain only the context information between
the images. Therefore, when tcontext < t < tedit, we use the following noise estimation output:

ref = ϵθ(zt
ϵt
i = ϵθ(zt
ϵt

ref , t, c; [Qref , Kref , Vref , fref ]),
i , t, c; [Qi, Kref , Vref , fref ]).

(3)

After tcontext, we just use estimated output without using any self-attention injection strategy.

4

Figure 2: Qualitative Evaluation of 3D scene editing. Our method outperforms baselines in both of
semantic editing and overall style transfer.

4 Experiments

4.1

3D Scene Editing

Baselines. For evaluating 3D scene editing, we compared our proposed method with state-of-the-art
3D scene editing methods. For early method which use pre-trained CLIP, we used CLIP-NeRF [19]
and Nerf-Art [20] as our baseline models. They fine-tuned the pre-trained model with guiding
rendered images with text conditions using CLIP. For fair comparison, both models were implemented
with same TensoRF[33] backbone. For improved baselines which utilize text-to-image diffusion
model, we set Instruct-NeRF2NeRF(IN2N) [34] and ED-NeRF [24] as our baselines. IN2N is an
image editing method that resembles our approach in its utilization of a T2I model to edit rendered

5

Figure 3: Qualitative Evaluation of Panorama editing. We compare the sampled panorama outputs.
Our method outperforms baselines showing realistic output with high structural consistency.

images. It sequentially replaces training images with edited images during the NeRF training process
to achieve the desired editing. ED-NeRF is a more recent image editing technique that employs a
score distillation method to incorporate the generative prior of a diffusion model into NeRF. It first
trains NeRF in latent space and then fine-tunes the parameters using score distillation.

Qualitative Results. To compare the qualitative editing results between our method and existing
approaches, we present the sampling results in Figure 2. We evaluated text-based 3D scene editing
on three different scenes. Early models of CLIP-NeRF can modify the semantics of the scene based
on the text description but suffer from severe artifacts. Advanced model of NeRF-Art exhibit reduced
artifacts compared to early models but still the outputs deviate from the target text description and
introduce unwanted artifacts. This is attributed to the direct transfer of CLIP information to NeRF,
due to the low performance of CLIP as it is not designed for generation task. More recent method
of IN2N produces fewer artifacts but fails to fully adhere to the text description, often remaining
at the original scene stage. This is due to the performance limitations of InstructPix2Pix, which is
the main editing model used in IN2N. Additionally, IN2N’s inconsistent image editing approach,
where each training image is edited independently, prevents the rapid propagation of individual image
editing outputs to NeRF. In case of ED-NeRF, it successfully modifies the scene semantics according
to the text description but significantly damages the structure of the source scene. This artifact is
likely caused by the stochastic nature of score distillation, leading to unstable training. Our proposed
method effectively edit the scene while preserving the structure of the source scene and following the
text description. It outperforms the baseline models not only in semantic object editing but also in
overall style transfer.

6

Method

CLIP-NeRF
NeRF-Art
IN2N
ED-NeRF
Ours

CLIP score

Text sim↑
0.2170
0.1472
0.1713
0.1835
0.2351

Consistency↑
0.9433
0.9512
0.9394
0.9091
0.9480

Method

SyncDiff
CSD
Ours

Score

Text sim↑
0.0942
0.1812
0.2053

Structure↑
0.3133
0.6232
0.5725

Method

CSD
Gen-1
P2V
Ours

CLIP score

Text sim↑
0.1344
0.2340
0.2271
0.2284

Consistency↑
0.9541
0.8801
0.9084
0.9473

(a) 3D scene editing

(b) Panorama editing

(c) Video editing

Table 2: Quantitative Evaluation Results. (a) For 3D Scene editing, our model outperforms the
baselines in CLIP scores, indicating better text alignment and view consistency. (b) In panorama
editing, our model shows higher CLIP score with decent LPIPS score, indicating better text alignment
with comparable structural consistency. (c) For video editing, our model outperforms the baselines in
CLIP scores, which shows our method shows better text matching and frame consistency.

Quantitative Results. To quantitatively evaluate the editing performance, we measured CLIP
directional score [35] and CLIP image context consistency score. To evaluate the text-output semantic
alignment, we calculated CLIP scores. However, for detailed measurement of editing performance,
we calculated improved directional CLIP score which considers both of source and output scene and
text descriptions. Also, we calculated CLIP image consistency score which measures CLIP similarity
score between the individual edited outputs within the series of outputs. With this method, we can
measure whether the output is semantically consistent. For validation, we calculated scores using 6
different scenes edited with 2 text condition for each scene. For each scene, we rendered 120 images
from novel camera view directions and calculated averaged scores for those images. For CLIP model,
we used CLIP-L/14 which is large model trained with 14x14 patch.

In Table 1a, early model of CLIPNerf shows high text score with decent view consistency, but we
already observed severe artifact in our qualitative results. For other methods of Nerf-Art, IN2N, and
ED-NeRF, the methods failed to follow the text condition showing relative low score in directional
CLIP score. Also, for ED-NeRF, the model suffer from low cross-view consistency score. We
conjecture that it comes from unstable training nature of score distillation sampling. In our proposed
method, we obtained the best text-image alignment score and second best in cross-view context
consistency scores. These results indicate that our method can consistently edit the source scenes
with target conditioning text. Rendered samples are in our anonymous project page.1

4.2 Panorama Image Editing

Baselines. For panorama image editing, we leveraged two different baseline methods, SyncDiffu-
sion [16] and Collaborative Score Distillation (CSD) [15]. SyncDiffusion uses posterior sampling
based method for maintaining the context of cross-patch sampling path. Also, CSD use score distilla-
tion sampling to edit the large resolution and video images with cross-image consistent optimization.
As our baseline of SyncDiffusion is originally designed for novel image generation, we combined the
method with DDIM inversion to apply the method in image editing.

Qualitative Results.
In Figure 3, we show the qualitative comparison results. In SyncDiffusion
output, we can observe that the output image follows text description with realistic quality, but the
image failed to maintain the original source image structure. In CSD output, the output can edit the
source images with target text with decent consistency. However, the method still could not fully
edit the image with target text, and often the method suffer from unwanted artifact such as jittering
in background regions. In our method, we can successfully change the semantic of source image to
target text, while maintaining the original structure of source images.

Quantitative Results. To quantitatively evaluate our proposed method, we again used CLIP text
score to measure output-text alignment. Different from our 3D case, our source image patches are
not similar in structural aspect, therefore measure cross-view consistency is not relevant in this case.
Instead, we measured the LPIPS perceptual similarity between the cropped patches from source
and output images to measure the structural consistency between source and output. For evaluation,
we experimented with 5 different images with 5 different text conditions for each image. Table 1b
shows the results. Our model shows best in CLIP text score, and similar score of structural similarity
between CSD. Since our baseline Syncdiffusion fails to contain source image structure, it shows
degraded performance in both of CLIP and structural score.

1https://unifyediting.github.io/

7

Figure 4: Qualitative evaluation of video editing. Our method shows better cross-frame consistency
with text-output semantic alignment compared to baseline methods.

4.3 Video Editing

Baselines. For evaluation of video editing, we use three different baseline methods. As recent method
which use pre-trained video diffusion model we use open-source editing method of Gen-1 [29]. More
recent approach of Pix2Vid [9] use only 2D diffusion model to sample the context-consistent outputs
using whole self-attention feature injection. We also use CSD again for video editing baseline.

Qualitative Results. For qualitative results, we show the sampled outputs in Fig. 4. For consistent
editing methods of CSD, the method often failed to properly edit the output with target text conditions.
For video-diffusion based Gen-1, the output follow the text condition but the method suffer from

8

Figure 5: Results of custom concept editing. We can successfully transfer the semantic of custom
concepts to various modalities with our proposed method.

Figure 6: Results of local editing. We show the edited output using text condition "Table and chair
on the desert". Our method can independently edit the designated region with additional masks.

low cross-frame consistency and unwanted artifacts. In Pix2Vid, the output shows better cross frame
consistency with proper text-guided semantic change, but still the method suffer from inconsistency
when the frame is largely changed from starting point. In our case, we can edit the consecutive
images with text condition with consistent context. More samples are in our project page.

Quantitative Results. To quantitatively evaluate the video editing performance, we used same
evaluation metric to our 3D editing case. In Table 1c, baseline CSD shows lowest text matching score
while highest frame consistency, which indicate the the method fails to edit the video. In Gen-1, the
method showes highest text alignment score but lowest cross-frame consistency, which also indicate
that it fails to generate consistent images. Our method shows best performance considering both of
text alignment and frame consistency.

4.4 Additional Experiments

Editing with Custom Concept. Since our method can accurate apply the text-to-2D image gen-
eration model performance to other modality, we can incorporate custom concept-aware editing to
our framework. First, we trained the custom concept aware model using Custom Diffusion [36]
framework, then applied our proposed method. Figure 5 shows the output of custom concept semantic
transfer. Our edited outputs follow the overall semantic attribute of custom concepts, while each
frames maintain common context.

Editing for Local Regions By incorporating additional mask information, we enable localized
editing within specific regions of the image. To achieve this, we employ the CLIPseg [37] model to
extract mask information Mi from sequential images Ii using words (e.g. "ground") as queries for
the target region. During the sampling process, we combine the U-Net output ϵt
i and DDIM inverted
noise ϵinv
. As demonstrated in the Figure 6,
this approach allows us to preserve the background while focusing the editing on the desired region.
Furthermore, semantic consistency is maintained across images, even within the localized region.

through the mask such as: ϵ = Mi · ϵt

i + (1 − Mi) · ϵinv

i

i

More Details. Experimental settings, ablation study, and more samples are in our appendix.

5 Conclusion

In this paper, we present a novel editing method that enables unified editing across diverse modalities,
including 3D scenes, videos, and panorama images, utilizing only a basic 2D image text-to-image
diffusion model. Our approach leverages the sequential nature of images in different modalities
and introduces a novel inverted feature injection technique to preserve context information while
maintaining high editing performance. Extensive experiments demonstrate the superior editing
capabilities of our method compared to existing baseline models on 3D scenes, videos, and panorama.

9

References

[1] Narek Tumanyan, Michal Geyer, Shai Bagon, and Tali Dekel. Plug-and-play diffusion features for text-
driven image-to-image translation. In Proceedings of the IEEE/CVF Conference on Computer Vision and
Pattern Recognition, pages 1921–1930, 2023.

[2] Amir Hertz, Ron Mokady, Jay Tenenbaum, Kfir Aberman, Yael Pritch, and Daniel Cohen-or. Prompt-to-
prompt image editing with cross-attention control. In The Eleventh International Conference on Learning
Representations, 2023.

[3] Ron Mokady, Amir Hertz, Kfir Aberman, Yael Pritch, and Daniel Cohen-Or. Null-text inversion for editing

real images using guided diffusion models, 2022.

[4] Ben Poole, Ajay Jain, Jonathan T Barron, and Ben Mildenhall. Dreamfusion: Text-to-3d using 2d diffusion.

arXiv preprint arXiv:2209.14988, 2022.

[5] Zhengyi Wang, Cheng Lu, Yikai Wang, Fan Bao, Chongxuan Li, Hang Su, and Jun Zhu. Prolific-
dreamer: High-fidelity and diverse text-to-3d generation with variational score distillation. arXiv preprint
arXiv:2305.16213, 2023.

[6] David Junhao Zhang, Jay Zhangjie Wu, Jia-Wei Liu, Rui Zhao, Lingmin Ran, Yuchao Gu, Difei Gao, and
Mike Zheng Shou. Show-1: Marrying pixel and latent diffusion models for text-to-video generation. arXiv
preprint arXiv:2309.15818, 2023.

[7] Omer Bar-Tal, Hila Chefer, Omer Tov, Charles Herrmann, Roni Paiss, Shiran Zada, Ariel Ephrat, Junhwa
Hur, Guanghui Liu, Amit Raj, Yuanzhen Li, Michael Rubinstein, Tomer Michaeli, Oliver Wang, Deqing
Sun, Tali Dekel, and Inbar Mosseri. Lumiere: A space-time diffusion model for video generation, 2024.

[8] Daquan Zhou, Weimin Wang, Hanshu Yan, Weiwei Lv, Yizhe Zhu, and Jiashi Feng. Magicvideo: Efficient

video generation with latent diffusion models, 2023.

[9] Duygu Ceylan, Chun-Hao Huang, and Niloy J. Mitra. Pix2video: Video editing using image diffusion.

2023.

[10] Gwanghyun Kim, Taesung Kwon, and Jong Chul Ye. Diffusionclip: Text-guided diffusion models for
robust image manipulation. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern
Recognition, pages 2426–2435, 2022.

[11] Gihyun Kwon and Jong Chul Ye. Diffusion-based image translation using disentangled style and content

representation. In The Eleventh International Conference on Learning Representations, 2023.

[12] Mingi Kwon, Jaeseok Jeong, and Youngjung Uh. Diffusion models already have a semantic latent space.

In The Eleventh International Conference on Learning Representations, 2023.

[13] Robin Rombach, Andreas Blattmann, Dominik Lorenz, Patrick Esser, and Björn Ommer. High-resolution
image synthesis with latent diffusion models. In Proceedings of the IEEE/CVF conference on computer
vision and pattern recognition, pages 10684–10695, 2022.

[14] Gaurav Parmar, Krishna Kumar Singh, Richard Zhang, Yijun Li, Jingwan Lu, and Jun-Yan Zhu. Zero-shot

image-to-image translation, 2023.

[15] Subin Kim, Kyungmin Lee, June Suk Choi, Jongheon Jeong, Kihyuk Sohn, and Jinwoo Shin. Collaborative

score distillation for consistent visual synthesis. arXiv preprint arXiv:2307.04787, 2023.

[16] Yuseung Lee, Kunho Kim, Hyunjin Kim, and Minhyuk Sung. Syncdiffusion: Coherent montage via
synchronized joint diffusions. In Thirty-seventh Conference on Neural Information Processing Systems,
2023.

[17] Omer Bar-Tal, Lior Yariv, Yaron Lipman, and Tali Dekel. Multidiffusion: Fusing diffusion paths for

controlled image generation. arXiv preprint arXiv:2302.08113, 2023.

[18] Ben Mildenhall, Pratul P Srinivasan, Matthew Tancik, Jonathan T Barron, Ravi Ramamoorthi, and Ren
Ng. Nerf: Representing scenes as neural radiance fields for view synthesis. Communications of the ACM,
65(1):99–106, 2021.

[19] Can Wang, Menglei Chai, Mingming He, Dongdong Chen, and Jing Liao. Clip-nerf: Text-and-image
driven manipulation of neural radiance fields. In Proceedings of the IEEE/CVF Conference on Computer
Vision and Pattern Recognition, pages 3835–3844, 2022.

[20] Can Wang, Ruixiang Jiang, Menglei Chai, Mingming He, Dongdong Chen, and Jing Liao. Nerf-art:
Text-driven neural radiance fields stylization. IEEE Transactions on Visualization and Computer Graphics,
2023.

[21] Hyeonseop Song, Seokhun Choi, Hoseok Do, Chul Lee, and Taehyeong Kim. Blending-nerf: Text-driven
localized editing in neural radiance fields. In Proceedings of the IEEE/CVF International Conference on
Computer Vision (ICCV), pages 14383–14393, October 2023.

10

[22] Alec Radford, Jong Wook Kim, Chris Hallacy, Aditya Ramesh, Gabriel Goh, Sandhini Agarwal, Girish
Sastry, Amanda Askell, Pamela Mishkin, Jack Clark, et al. Learning transferable visual models from
natural language supervision. In International conference on machine learning, pages 8748–8763. PMLR,
2021.

[23] Etai Sella, Gal Fiebelman, Peter Hedman, and Hadar Averbuch-Elor. Vox-e: Text-guided voxel editing of

3d objects. arXiv preprint arXiv:2303.12048, 2023.

[24] Jangho Park, Gihyun Kwon, and Jong Chul Ye. Ed-nerf: Efficient text-guided editing of 3d scene with

latent space nerf, 2024.

[25] Hyelin Nam, Gihyun Kwon, Geon Yeong Park, and Jong Chul Ye. Contrastive denoising score for

text-guided latent diffusion image editing, 2024.

[26] Bernhard Kerbl, Georgios Kopanas, Thomas Leimkühler, and George Drettakis. 3d gaussian splatting for

real-time radiance field rendering. ACM Transactions on Graphics, 42(4), July 2023.

[27] Yiwen Chen, Zilong Chen, Chi Zhang, Feng Wang, Xiaofeng Yang, Yikai Wang, Zhongang Cai, Lei Yang,
Huaping Liu, and Guosheng Lin. Gaussianeditor: Swift and controllable 3d editing with gaussian splatting,
2023.

[28] Jay Zhangjie Wu, Yixiao Ge, Xintao Wang, Stan Weixian Lei, Yuchao Gu, Yufei Shi, Wynne Hsu, Ying
Shan, Xiaohu Qie, and Mike Zheng Shou. Tune-a-video: One-shot tuning of image diffusion models for
text-to-video generation. In Proceedings of the IEEE/CVF International Conference on Computer Vision,
pages 7623–7633, 2023.

[29] Patrick Esser, Johnathan Chiu, Parmida Atighehchian, Jonathan Granskog, and Anastasis Germanidis.

Structure and content-guided video synthesis with diffusion models, 2023.

[30] Hyeonho Jeong, Geon Yeong Park, and Jong Chul Ye. Vmc: Video motion customization using temporal

attention adaption for text-to-video diffusion models. arXiv preprint arXiv:2312.00845, 2023.

[31] Chenyang Qi, Xiaodong Cun, Yong Zhang, Chenyang Lei, Xintao Wang, Ying Shan, and Qifeng Chen.

Fatezero: Fusing attentions for zero-shot text-based video editing, 2023.

[32] Jiaming Song, Chenlin Meng, and Stefano Ermon. Denoising diffusion implicit models. arXiv preprint

arXiv:2010.02502, 2020.

[33] Anpei Chen, Zexiang Xu, Andreas Geiger, Jingyi Yu, and Hao Su. Tensorf: Tensorial radiance fields. In

European Conference on Computer Vision, pages 333–350. Springer, 2022.

[34] Ayaan Haque, Matthew Tancik, Alexei A Efros, Aleksander Holynski, and Angjoo Kanazawa. Instruct-

nerf2nerf: Editing 3d scenes with instructions. arXiv preprint arXiv:2303.12789, 2023.

[35] Rinon Gal, Or Patashnik, Haggai Maron, Gal Chechik, and Daniel Cohen-Or. Stylegan-nada: Clip-guided

domain adaptation of image generators. arXiv preprint arXiv:2108.00946, 2021.

[36] Nupur Kumari, Bingliang Zhang, Richard Zhang, Eli Shechtman, and Jun-Yan Zhu. Multi-concept
customization of text-to-image diffusion. In Proceedings of the IEEE/CVF Conference on Computer Vision
and Pattern Recognition, pages 1931–1941, 2023.

[37] Timo Lüddecke and Alexander Ecker. Image segmentation using text and image prompts. In Proceedings
of the IEEE/CVF Conference on Computer Vision and Pattern Recognition, pages 7086–7096, 2022.

[38] Jordi Pont-Tuset, Federico Perazzi, Sergi Caelles, Pablo Arbeláez, Alex Sorkine-Hornung, and Luc Van

Gool. The 2017 davis challenge on video object segmentation, 2018.

11

Appendix

A Implementation Details

3D Scene Editing. For 3D scene editing, we utilized the dataset provided by original NeRF [18]. Specifically,
we conducted experiments on the local light field fusion (LLFF) dataset, which consists of real-world scenes.
The LLFF dataset comprises 20-40 multi-view images for a single scene along with corresponding camera
geometry information. We were able to reconstruct edited 3D scenes by sequentially editing training images
using our proposed sampling method for a scene, then trained the NeRF model on the edited images. For this
purpose, we set the reference image Iref as the first image in training set I0 and set the remaining training
images as sequential images. All images were edited using Stable Diffusion v2.1 and have a resolution of
512x512. In all cases, we used T = 50 for timestep, and for tedit, we set it to 20 when significant semantic
changes were required and 15 for style transfer where the structure was largely preserved. tcontext was set to 50.
We employed the TensoRF [33] model as the NeRF backbone model. Instead of training from scratch using the
edited scenes, we fine-tuned for approximately 5,000 steps from a 3D scene model pre-trained with the source
images. During the training process, we used the same hyperparameters setting to the previous work.

Panorama Image Editing. For panorama image editing, we referred to the source code of MultiDiffusion [17].
The images were resized to a resolution of 512x2048, and during training, the images were cropped into
sub-images with a stride of 256 and a patch size of 512. We used series of cropped images as the editing image
set. In these images, we employed sequential referencing strategy which is using the previous sequence image
Ii−1 as reference image. More specifically, for the editing process of I1, I0 served as the reference Iref , and for
I2 editing, I1 became the reference. We employed MultiDiffusion’s sampling method which is averaging the
score estimation of the overlapping region by the amount of overlapping times, enabling seamless editing of
high-resolution images. For timestep, we also used T = 50. In this case, we set both tedit and tcontext to 20, as
good sample quality could be obtained by not injecting attention for later timesteps.

Video Editing. For video editing, we utilized the DAVIS dataset [38]. We extracted frames from the video and
edited them individually. Since editing full frames took a significant amount of sampling time, we subsampled
approximately 30-40 frames for editing. Similar to the panorama image case, we employed a sequential sampling
approach where the previous frame served as the reference for editing the subsequent frame. For timestep, we
used T = 50 and tedit was set to 15. tcontext was set to 50.

Efficiency Comparison. During the experiments, we conducted all the experiments using single RTX 3090
24GB GPU. Since our method require sequential image editing, sampling time varies by different modalities. In
3D scene editing, overall sampling time for 35 training images is 12 minutes. For NeRF fine-tuning with edited
images, 5,000 step takes about 3 minutes. The baseline ED-NeRF which require training additional latent NeRF
takes about 14 minutes. Instruct Nerf2Nerf takes longer time over 1 hour as it requires alternative dataset change.
For CLIP-based editing methods of CLIP-NeRF and NerF-art, the method require 6 minutes and 15 minutes,
respectively. Considering the output quality, our proposed method has better efficiency compared to baseline
methods.

For panorama image editing, the cropped images are 7 samples if we use 512x2048 image. Therefore the
sampling time is about 3 minutes. In case of baseline CSD, it takes about 2 minutes for 200 step optimization. In
case of syncdiffusion, the method also takes about 3 minutes.

In video editing, we usually used 40 frames which takes about 14 minutes in our case. In Pix2Vid, the method
takes about 12 minutes as it use similar sequential sampling process. In CSD, the method takes longer time over
20 minutes, as it require optimization process for all frames. In Gen-1, sampling time is about 1 minute, as we
used faster cloud GPU service which is provided by the authors. Overall, out method shows similar efficiency
compared to baseline methods when it comes to training time and GPU resources.

B Ablation Study

To assess the significance of each component in our inverted feature injection technique, we conducted an
ablation study by evaluating different attention injection scenarios against our best setting. A shown in Fig. 7, (a)
when we excluded resnet features during inverted feature injection, the overall structure of the output images was
partially preserved. However, the images deviated significantly from the core content of the source image, often
transforming into unrelated images. This highlights the crucial role of residual layer features in maintaining the
core content of the edited images. (b) Eliminating query features from the feature injection stage resulted in the
inability of the sampled output to follow the structure of the source image at the detail level. This indicates that
query features play a vital role in capturing fine-grained details and ensuring that the editing process aligns with
the source image’s structure. (c) Removing key features from the feature injection stage led to the collapse of the
content structure in the output with generating blurry outputs. This demonstrates the essential contribution of
key features in conveying contextual information, which is crucial for maintaining the overall structure of the

12

Figure 7: Ablation Study Results. Results for editing video using text prompt "tiger". Our best
setting successfully edit the source to target text semantic while preserving the context. (a) without
injecting inverted features of resnet, overall context semantic is not maintained. (b) Without injecting
inverted query features, the output loses context consistency in detail. (c) Without injecting inverted
key features, the output structure is severely damaged. (d) Without injecting inverted value features,
the output context is not maintained from reference.

edited image. (d) Excluding value features from the injection stage also resulted in a significant deterioration of
the content structure, leaving only a rough outline of the original image. This suggests that value features are
important in preserving the detailed content information.

C Limitations and Potential Impacts

Our method relies on the semantic information of existing frames. Therefore, maintaining consistency can be
challenging when the semantic distance between sequential frames is significantly large. This could limit the
applicability of our method to long video editing tasks. The ability to edit using obscene text prompts raises
ethical concerns, particularly when applied to images of real people. To address these concerns, implementing
appropriate language filtering mechanisms is crucial.

D Additional Results

We show additional results in Figures 8, 9, and 10

13

Figure 8: Additional Results of panorama image editing. We show the edited panorama image
output.

14

Figure 9: Additional Results of 3D scene editing. We show the edited 3D scene outputs.

15

Figure 10: Additional Results of video editing. We show the edited video outputs.

16

