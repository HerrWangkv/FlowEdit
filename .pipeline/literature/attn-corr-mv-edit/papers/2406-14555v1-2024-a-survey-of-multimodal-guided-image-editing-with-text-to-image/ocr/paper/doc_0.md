4
2
0
2

n
u
J

0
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
5
5
5
4
1
.
6
0
4
2
:
v
i
X
r
a

JOURNAL OF LATEX CLASS FILES, VOL. 14, NO. 8, AUGUST 2015

1

A Survey of Multimodal-Guided Image Editing
with Text-to-Image Diffusion Models

Xincheng Shuai, Henghui Ding, Xingjun Ma, Rongcheng Tu,
Yu-Gang Jiang, Fellow, IEEE, Dacheng Tao, Fellow, IEEE

Abstract—Image editing aims to edit the given synthetic or real image to meet the specific requirements from users. It is widely
studied in recent years as a promising and challenging field of Artificial Intelligence Generative Content (AIGC). Recent significant
advancement in this field is based on the development of text-to-image (T2I) diffusion models, which generate images according to text
prompts. These models demonstrate remarkable generative capabilities and have become widely used tools for image editing.
T2I-based image editing methods significantly enhance editing performance and offer a user-friendly interface for modifying content
guided by multimodal inputs. In this survey, we provide a comprehensive review of multimodal-guided image editing techniques that
leverage T2I diffusion models. First, we define the scope of image editing from a holistic perspective and detail various control signals
and editing scenarios. We then propose a unified framework to formalize the editing process, categorizing it into two primary algorithm
families. This framework offers a design space for users to achieve specific goals. Subsequently, we present an in-depth analysis of
each component within this framework, examining the characteristics and applicable scenarios of different combinations. Given that
training-based methods learn to directly map the source image to target one under user guidance, we discuss them separately, and
introduce injection schemes of source image in different scenarios. Additionally, we review the application of 2D techniques to video
editing, highlighting solutions for inter-frame inconsistency. Finally, we discuss open challenges in the field and suggest potential future
research directions. We keep tracing related works at https://github.com/xinchengshuai/Awesome-Image-Editing.

Index Terms—Image Editing, AIGC, Multimodal, Text-to-Image Diffusion Model, Survey

✦

1 INTRODUCTION

W ITH the development of cross-modal datasets [1], [2], [3],

[4], [5], [6], [7] and generative frameworks [8], [9], [10],
[11], [12], emerging large-scale text-to-image (T2I) models [13],
[14], [15] enable human beings to create desired images, leading to
Artificial Intelligence Generative Content (AIGC) era in computer
vision. Most of these works are based on diffusion models [12],
a popular generative framework that is widely studied. Recently,
numerous works explore the applications of these diffusion-based
models in other fields, like image editing [16], [17], [18], [19],
[20], [21], 3D generation / editing [22], [23], [24], video genera-
tion / editing [25], [26], [27], [28] and so on. Unlike image gener-
ation, editing aims for secondary creation, which modifies desired
elements in source image and retains semantic-unrelated contents.
There is room for further improvement in quality and applicability,
making editing still a promising and challenging task. In this work,
we provide a comprehensive review of multimodal-guided image
editing techniques that leverage T2I diffusion models.

There are surveys [174], [175], [176], [177], [178] reviewing
state-of-the-art diffusion-based methods from different aspects,
such as image restoration [179], super-resolution [176], medical
image analysis [177], etc. Compared with these surveys, we
focus on techniques in the field of image editing. Two concurrent
works [175], [178] are related to our survey. Among them, [178]
introduces the application of diffusion models in image editing
and categories relevant papers based on their learning strategies.

• Xincheng Shuai, Henghui Ding, Xingjun Ma, and Yu-Gang Jiang are with
Fudan University, Shanghai, China. E-mail: henghui.ding@gmail.com
• Rongcheng Tu and Dacheng Tao are with Nanyang Technological Univer-

sity, Singapore.

Compared with it, we discuss the topic from a novel and holistic
perspective, and propose a unified framework to formalize the
editing process. We find that
the interpretation of editing is
limited and incomplete in previous literature [16], [32], [66],
[178]. These works restrict the scope of preserved concepts and
intend to reconstruct maximal amount of details from source
image. However, this common setting excludes the maintenance
of some high-level semantics, like identity, style and so on. To
address this issue, we first provide a rigorous and comprehensive
definition of editing, and include more relevant studies like [37],
[38], [61], [146] in this survey. Fig. 1 illustrates various scenarios
meeting our definition. It is worth noting that some generation
tasks like customization [41], [54] and conditional generation
with image guidance [37], [134] all conform to our discussion
scope. These tasks are discussed in another concurrent work [175]
that focuses on controllable generation. Secondly, we integrate
reviewed methods into an unified framework, which separates the
editing process into two algorithm families, i.e., inversion and
editing algorithms. In [178], a similar framework is introduced
to unify the methods that do not need training or test-time fine-
tuning. Differently, our framework is more versatile for the gener-
alized editing scenarios in discussion. Meanwhile, the framework
provides a design space for users to combine proper techniques
depending on their specific purposes. Experiments in the survey
demonstrate the characteristics of different combinations along
with their applicable scenarios. Furthermore, we also investigate
the extension of 2D approaches [32], [180] in video editing [165],
[173] and concentrate on their solutions of temporal inconsistency,
completing the missing part in research area.

We conduct an extensive survey of over three hundred papers,
and examine the essence and internal logic of existing methods.

 
 
 
 
 
 
JOURNAL OF LATEX CLASS FILES, VOL. 14, NO. 8, AUGUST 2015

2

Fig. 1: Editing tasks meeting our definition. We categorize editing tasks into content-aware and content-free groups, and enumerate
several source-target pairs along with corresponding control signals for each scenario. The sample images are from [29], [30], [31],
[32], [33], [34], [35], [36], [37], [38], [39], [40].

This survey mainly focuses on studies based on T2I diffusion mod-
els [13], [14], [181]. In Section 2, diffusion model and techniques
in T2I generation are introduced, offering a basic theoretical
background. In Section 3, we give the definition of image editing
and discuss several important aspects, such as user guidance of
different modalities, editing scenarios, and some qualitative and
quantitative metrics for evaluation. Meanwhile, we formalize the
proposed unified framework to integrate existing methods. Next,
the major components of our framework are discussed in Section 4
and Section 5 respectively. Inversion algorithm captures concepts
to be preserved from source images, while editing algorithm
aims to reproduce visual elements under user guidance, achieving
both content consistency and semantic fidelity. In Section 6,
we examine the different combinations of inversion and editing
algorithms, and investigate their characteristics and applicable
scenarios, thereby guiding users to choose proper methods for

distinct targets. Since training-based approaches [20], [119], [122],
[182] learn to directly transform the source image to target one,
we discuss these works in Section 7 and elaborate injection
schemes of source image in different tasks. Section 8 introduces
the extension of image editing in video domain. Due to the scarcity
of video data, directly applying image-domain methods often
leads to inter-frame inconsistencies. This section discusses several
solutions in existing works [158], [164], [166], [171]. Finally, we
discuss the unresolved challenges in Section 9, offering potential
future research directions. Fig. 2 demonstrates the organization of
our work and categorizes reviewed papers in each section.

2 PRELIMINARIES
Herein we introduce some fundamental aspects of diffusion mod-
els and text-to-image generation, providing a basic theoretical
background to facilitate the understanding of the survey.

JOURNAL OF LATEX CLASS FILES, VOL. 14, NO. 8, AUGUST 2015

3

Inversion Algorithm (§ 4)

s
l
e
d
o
M
n
o
i
s
u
f
f
i

D

I
2
T
h
t
i

w
g
n
i
t
i
d
E
e
g
a
m

I

d
e
d
i
u
G

-
l
a
d
o
m

i
t
l
u
M

Editing Algorithm (§ 5)

Training-Based Image
Editing (§ 7)

Tuning-Based
Inversion (§ 4.1)

Forward-Based
Inversion (§ 4.2)

Attention-Based
Editing Algorithm
(§ 5.1)

Blending-Based
Editing Algorithm
(§ 5.2)

(i) Textual Space: TI [41] , DreamArtist
MATTE [39] , Concept Decomposition [48] , Reversion [40] , ADI [49] , Lego [50]
(ii) Model Space: DreamBooth [38] , He et al. [51] , DCO [52] , FaceChain-SuDe [53] , CustomDiffusion [54] ,
Cones2 [55] , Cones [56] , SVDiff [57] , LoRA [58] , ANOVA [59] , CatVersion [60], Break-a-Scene [61] , Clic [62]
(iii) Image Adapter Space: InST [36] , DisenBooth [63] , Cai et al. [64] , ViCo [65]

[42] , UniTune [43] , HiPer [44] , XTI [45] , NeTI [46] , ProSpect [47] ,

(i) DDIM Inversion: NTI [66] , PTI [67] , StyleDiffusion [68] , KV Inversion [69] , NPI [70] , ProxEdit [71],
FPI [72] , AIDI [73] , EDICT [74] , BDIA [75] , PnP Inversion [76] , pix2pix-zero [18] , ReGeneration [77] , DPL [78]
(ii) DDPM Inversion: CycleDiffusion [79] , DDPM Inversion [80]

(i) Manipulation in Cross-Attention Mechanism: P2P [32] , Custom-Edit [81], Object-Shape Variation [82] , FoI [83]
(ii) Manipulation in Self-Attention Mechanism: PnP [16] , FPE [84] , PhotoSwap [85] , DreamMatcher [86] ,
TF-ICON [87] , HD-Painter [88] , DesignEdit [34] , MasaCtrl [17] , TIC [89] , Cross-Image Attention [33] ,
StyleInjection [90] , Z* [91]

(i) Blending in Spatial Space: BLD [92] , High-Resolution Blended Diffusion [93], Differential Diffusion [94] ,
DreamEdit [95] , OIR [95] , DiffEdit [96] , Watch Your Steps [97] , Zone [98] , PFB-Diff [99] ,
Tuning-Free Image Customization [100]
(ii) Blending in Semantic Space: Imagic [19] , Forgedit [101] , PTI [67] , Wu et al. [102] , DAC [103]

Score-Based Editing
Algorithm
(§ 5.3)

(i) Multi-Noise Guidance: SEGA [104] , LEDITS [105], LEDITS++ [30] , Stable Artist [106]
(ii) Multi-Expert Guidance: SINE [107] , DCO [52]
(iii) Energy Function Guidance: NMG [108], Self-Guidance [109] , DragonDiffusion [110] , MagicRemover [111] ,
FreeControl [112] , DiffEditor [113]

Optimization-Based
Editing Algorithm
(§ 5.4)

(i) Optimization under Image-Level Loss: RDM [114]
(ii) Optimization under Feature-Level Loss: DragDiffusion [35] , Pick-and-Draw [115] , EBM [11]
(iii) Optimization under Score Distillation Loss: DDS [116] , CDS [117] , Ground-a-Score [118]

Content-Aware Editing
(§ 7.1)

Content-Free Editing
(§ 7.2)

Utilization of Motion
Prior (§ 8.1)

(i) Instruction-Based Image Editing: InstructPix2Pix [119] , MagicBrush [120], HIVE [121] , InstructDiffusion [122],
Emu-Edit [123] , MGIE [124], SmartEdit [125]
(ii) Image Inpainting: Imagen Editor [126] , SmartBrush [127] , PowerPaint [128] , PbE [31] , ObjectStitch [129] ,
RIC [130] , PhD [131] , AnyDoor [20]
(iii) Image Translation: ControlNet [37] , T2I-Adapter [132] , SCEdit [133] , UniControl [134] , Cocktaik [135] ,
Uni-ControlNet [136] , CycleNet [137] , CycleGAN-Turbor [138]

(i) Subject-Driven Customization: Taming [139] , InstantBooth [140] , E4T [141] , ProFusion [142] ,
FastComposer [143] , PhotoMaker [144] , Photoverse [145] , InstantID [146] , ELITE [147] , BLIP-Diffusion [148] ,
Domain-Agnostic [149] , UMM [150] , SuTI [151] , Subject-Diffusion [152] , Instruct-Imagen [153]
(ii) Attribute-Driven Customization: ArtAdapter [154] , DreamCreature [155] , Lee et al. [156] , pOps [157]

Dreamix [158] , AnyV2V [159] , Gen-1 [160] , FlowVid [161]

Extension in Video Editing
(§ 8)

Cross-Frame Attention
(§ 8.2)

TAV [162] , EAV [163] , Video-P2P [164] , FateZero [165]

Propagation of Image
Information (§ 8.3)

TEXT2LIVE [166] , VidEdit [167] , StableVideo [168] , Shape-Aware NLA [169], DiffusionAtlas [170] ,
TokenFlow [171] , Fairy [172] , VidToMe [173] , FLATTEN [27]

Fig. 2: Organization of the survey.

2.1 Denoising Diffusion Probabilistic Models

directly derived from z0:

Recently, Denoising Diffusion Probabilistic Models (DDPMs)
[12] have been widely explored in image generation and related
tasks [13], [17], [24], [66], [119], [166], [183], [184] because
of the powerful capability of modeling complicated distribution.
DDPMs consist of two T -step Markov processes. From 0 to
T , forward process iteratively introduces independent Gaussian
noise into image. As the number of iterations approaches T , the
noisy image becomes to pure Gaussian noise. Reversely, backward
process transforms the noise back to clean image. From T to 0,
diffusion models predict the injected noise in current step and
denoise to infer the next latent.
• Forward & Backward Processes in DDPM. Given the input
image z0 and step 1 ≤ t ≤ T , the forward process of DDPM
F DP

f w is formalized as:

zt = F DP

f w (zt−1, t − 1)
= (cid:112)1 − βtzt−1 + (cid:112)βtϵt,

(1)

where βt is the hyperparameter specified by variance scheduler,
and ϵt ∼ N (0, I) is injected noise. Furthermore, zt can also be

√

zt =

¯αtz0 +

√

1 − ¯αtϵ0
t ,

(2)

where ¯αt = (cid:81)t
noise in t step. Reversely, backward process F DP
latent to clean image, which is formalized as:

i=1 αi and αt = 1 − βt. ϵ0

t is introduced Gaussian
bw denoises the

zt−1 = F DP

bw (zt, t)
(cid:18)
1
√
αt

zt −

=

βt√

1 − ¯αt

(cid:19)

εθ (zt, t)

+ σtˆϵt,

(3)

where εθ (zt, t) is the estimation of injected noise, and θ rep-
resents network parameters. σt and ˆϵt are hyperparameter and
stochastic component in backward process respectively.

For training of noise estimation network εθ, the study [12]
proposes to minimize variational bound [9] of negative log-
likelihood, where the goal is solving:

arg min
θ

Ez0∼pdata,t∼U (1,T ),ϵ∼N (0,I)

(4)
where pdata is the distribution of training data. zt is obtained
through Eq. 2, and λt is time-variant weighting factor.

(cid:104)

λt ∥εθ (zt, t) − ϵ∥2(cid:105)

,

JOURNAL OF LATEX CLASS FILES, VOL. 14, NO. 8, AUGUST 2015

• Inversion & Sampling Processes in DDIM. Denoising Dif-
fusion Implicit Model (DDIM) [185] accelerates sampling in
DDPMs, where sampling process F DI

bw is given as:

zt−1 = F DI

bw (zt, t)
zt −

¯αt−1

√

=

√

1 − ¯αtεθ(zt, t)

√

¯αt

+ (cid:112)1 − ¯αt−1εθ(zt, t).
(5)

Rearranging Eq. 5 derives the DDIM inversion process F DI
f w :

zt = F DI
√

f w (zt−1, t − 1)
zt−1 −

√

=

¯αt

1 − ¯αt−1εθ(zt, t)
√

√

+

1 − ¯αtεθ(zt, t),

¯αt−1

(6)
which is widely used in editing to invert real image to latent space.
• Conditional Generation. For controllable generation, classifier-
guidance [186] introduces a noise-dependent classifier to steer
the backward process. Classifier-free guidance [187] provides
a solution without auxiliary classifier. It combines conditional
noise estimate εθ(zt, t, C) with unconditional term εθ(zt, t, ∅)
in backward process, where C and ∅ indicate condition and
null condition respectively. The predicted noise in classifier-free
guidance is expressed as:

˜εθ (zt, t, C, ∅, ω) = ω · εθ (zt, t, C) + (1 − ω) · εθ (zt, t, ∅) ,
(7)
where ω is guidance scale, and larger ω enhances the impact of
condition C in final result.
• Score Function. From score-based perspective [188], [189],
diffusion processes [12] can be generalized as representation of
stochastic differential equation (SDE), which is formalized as.

dz = f (z, t) + g(z)dw,

(8)

where f (z, t) and g(z) are drift coefficient and diffusion coeffi-
cient respectively, and w indicates Brownian motion. The reverse
process of Eq. 8 is given as:

dz = (cid:0)f (z, t) − g(z)2∇z log pt(z)(cid:1) dt + g(z)dw,

(9)

where ∇z log pt(z) is score function of pt(z), defined as gradient
of the log of noisy marginal distribution probability. Furthermore,
conditional score function is given as:

∇z log pt (z | C) =∇z log

(cid:18) pt (C | z) pt (z)
p(C)

(cid:19)

(10)

∝ ∇z log pt (z) + ∇z log pt (C | z) ,

where log pt (C | z) represents the posterior probability of C.

According to related literature [186], [190], the estimated noise

in DDPMs can be expressed as following equivalent form:
√

εθ(zt, t, C) = −

1 − ¯αt∇zt log pt(zt | C),

(11)

which facilitates the interconversion between score function and
predicted noise.

2.2 Text-to-Image Generation

Recently, numerous large-scale models [13], [14], [15], [181],
[191] are developed to achieve text-driven generation, which also
empower other related arenas [19], [25], [35], [168], [192], [193],
[194], [195]. In order to facilitate the discussion, we introduce
several fundamental aspects of T2I generation in following.

4

• Text Encoder. Text encoder [196], [197], [198] is one of
the indispensable components in current T2I models, which ex-
tracts expressive semantic features from text input. Among them,
CLIP [196] jointly trains text encoder and image encoder with
400 million text-image pairs to embed text and image in a mul-
timodal space. For large language models (LLMs), T5 [197] and
BERT [198] are trained on text-only corpus, which are equipped
with powerful comprehension and reasoning abilities. As indicated
in literature [14], these models exhibit dissimilar effects in image
generation. To handle with text input, text encoder converts each
discrete word to an unique token, which is used to retrieve the
token embedding in learned look-up table. Finally, these word-
level features are further processed to obtain the text embedding
that encompasses holistic semantic.
• Attention Mechanism. Transformer block [199] is default built-
in module in existing large-scale models because of it’s scalability.
Specifically, cross-attention enables the communication between
image features and text embedding, facilitating the text-guided
generation, while self-attention is responsible for capturing the
spatial correlation of image patches. The process of attention
mechanism is formalized as:

Attention(Q, K, V) = Softmax(

QKT
√
d

)V

(12)

= AV,

where, Q, K and V are query, key and value respectively, and d
indicates hidden dimension. A is attention map. In self-attention,
these variables are all calculated from image features through cor-
responding projection weights. Differently, cross-attention obtains
K and V from text features for cross-modal computation.
• Text-to-Image Model. Empowered by sophisticated text en-
coders [196], [197], there are various T2I models, like StableD-
iffusion [13], Imagen [14], DALLE-2 [15], GLIDE [191] and
so on [181], [200]. Slightly different from Eq. 4, the training
objective of these models is expressed as:

(cid:104)

λt ∥εθ (zt, t, C) − ϵ∥2(cid:105)

E(z0,C)∼pdata,t∼U (1,T ),ϵ∼N (0,I)

,
(13)
where C is specified as text condition. Among these models, since
the code of StableDiffusion is open-source, it is widely studied in
following works [22], [32], [171]. StableDiffusion builds on Latent
Diffusion Model (LDM) [13], which employs autoencoder [9],
[201], [202] to project input image to lower-dimensional space
for computing efficiency. Meanwhile, it adopts U-Net [203] as the
architecture of noise estimator and operates in latent space.

2.3 Notation
We list commonly used notations in TABLE 1 for facilitating
understanding of the survey. In remaining parts, we will indicate
condition C in formula if necessary to signify the inclusion of con-
ditional inputs, such as F DI
bw (zt, t, C). Meanwhile, in cases where
no differentiation is needed, we unify the forward (inversion) /
backward (sampling) process of DDPM and DDIM as Ff w / Fbw.

3 PROBLEM FORMULATION
Before investigating advanced methods, we first present our def-
inition of image editing and introduce several critical aspects,
like multimodal user guidance and editing scenarios involved in
our topic. Furthermore, we provide a detailed introduction to the
proposed unified framework. TABLE 2 illustrates these elements
of representative approaches.

JOURNAL OF LATEX CLASS FILES, VOL. 14, NO. 8, AUGUST 2015

TABLE 1: Commonly used notations in this survey.

Notations

z0 / zt / zT

˜εθ / εθ

Ff w / Fbw

F DP

f w / F DP
bw

F DI

f w / F DI
bw

SI / G / ze
0

t / ze
zs
t

ΦI / CI

Finv / Fedit

F N orm
edit

F T
inv / F F
inv
/ F Attn
/ F Blend
edit
edit
/ F Optim
edit

F Score
edit

Descriptions

Noisy latent in 0 / t / T step.

Noise estimation with / without classifier-free guidance.

Forward (Inversion) / Backward (Sampling) process.

Forward / Backward process in DDPM.

Inversion / Sampling process in DDIM.

Source image set / Guidance set / Edited image.

Noisy latent of source / editing image in t step.

Inversion clue / Source prompt.

Inversion / Editing algorithm.

Tuning-based / Forward-based inversion algorithm.

Normal / Attention-based / Blending-based
Score-based / Optimization-based editing algorithm.

3.1 Definition of Multimodal-Guided Image Editing
Given source image set SI and multimodal guidance set G, image
editing aims to identify the visual elements to be preserved upon
specific scenario and generate the edited image ze
0, which retains
desired contents in SI and reflects editing targets involved in
G. In our opinion, maintained concepts not only refer to low-
level semantic, e.g., pixels of editing-unrelated region, but also
some high-level semantic, e.g., identity or other attributes. Fig. 1
illustrates the examples of low-level semantics in rows 1-6, and
high-level cases in rows 7-8.

3.2 Multimodal User Guidance
For controllable editing guided by G, we list some commonly used
control signals of different modalities in following.
• Natural Language. Natural language is convenient and flexible
for human beings to describe particular purposes, which is widely
used in recent studies [16], [32], [38], [41], [66]. There are several
forms of textural guidance. The common one is static text, which
represents the target through a complete description. For example,
“a blue dog” indicates that the user wants to change the hair of
dog to blue color. For some works [66], [80], a pair of descriptions
is demanded to illustrate the difference before and after editing.
In contrast, instruction is more flexible, where a single command-
style sentence is used to depict purpose, like “turn the dog blue”.
• Image. Image is an intuitive representation that conveys the
semantic specified in visual content, which is hard to articulate
by language. The common form is natural image [31], [33],
which can be captured by ubiquitous devices, or synthesised by
generation models [14] [181]. For instance, if someone wishes to
transfer his / her painting style to source image, he / she only needs
to feed a certain amount of creations to editing method. Another
form is mask [246], [247], which is essentially a binary image and
indicates the interesting region to be modified. Mask is often used
as the auxiliary condition to implement local editing.
• User Interface. User interface, such as mouse operation (like
click and drag) [35], [109], sliding bar and input box [34], etc.,
provides a interactive way to manipulate the image. Algorithms
are responsible for translating specific user action to recognizable
numerical parameters. For example, users can drag the object
to target location, where editing methods transform the mouse
operation to point coordinates [35].
• Combination of Control Signals. Due to the richness of user
guidance, some methods [81], [92], [109], [110], [153] simultane-

ously accept multiple control signals of different modalities. For
example, several works [92], [127] use textural prompt and mask
for inpainting task to fill the area with semantic contents.

5

3.3 Editing Scenario

We enumerate most of editing scenarios /
reviewed methods and divide them into two groups.
• Content-Aware Editing. Tasks belonging to this group intend
to maintain low-level semantics that are unrelated with editing,
while achieving targets indicated in G.

tasks involved in

1) Local Editing. This subgroup modifies the image in local
area. 1. Object Manipulation. The task refers to addition
/ removal
/ replacement of designated object [32], [66].
2. Attribute Manipulation. This category aims to enhance
/ weaken / change the intrinsic attribute of object,
like
color, texture, pose and action, etc [17], [33], [69], [82].
3.Spatial Transformation. This task changes spatial property
of object [35], [109], [110], like translation, scaling, and local
distortion. 4. Inpainting. This category fills the interesting
area in source image with coherent content [92], [93].

2) Global Editing. Tasks in this subgroup modify the global
semantic of source image. 1. Style Change. This task changes
the style of source image to another one [33], [248]. 2. Image
Translation. The task transfers the image from source domain
to target domain, like depth map to natural image [37], [134].
• Content-Free Editing. In contrast to content-aware editing
tasks, this group aims to preserve high-level semantics and re-
produce concepts in the novel context guided by G.

1) Subject-Driven Customization: This task [57], [146] gen-
erates novel images of target subject, where the identity is
maintained.

2) Attribute-Driven Customization: Instead of learning a
holistic concept, this task [48], [50] extracts decoupled at-
tributes, like shape, style, texture, and action, etc., which can
be assigned to other objects.
Specifically, content-aware editing is the main topic discussed
in current works [16], [32], [178]. Unlike in this common setting,
our definition extends the range of discussion, where the preserved
concepts involve more aspects, such as identity, style and so on.
Therefore, several generation tasks meeting our definition are also
included in this survey, such as customization [38], [41], [46],
[54] and conditional generation under image guidance [37], [133],
[147]. We illustrate various editing scenarios along with different
control signals in Fig. 1. Significantly, since both textural and
image conditions are difficult to depict the editing purpose in
spatial transformation, most of tasks from this category receive
guidance from user interface, like mouse operation.

3.4 Evaluation of Image Editing

1) Content Consistency: The edited image ze

Regardless of editing tasks, there are two fundamental metrics for
evaluating the fidelity to source images and guidance respectively:
0 has to retain the
desired visual elements of SI . Several quantitative metrics
measure the consistency of source and edited images, such
as CLIP-I [196], LPIPS [249] and FID [250], where CLIP-I
calculates the cosine similarity of CLIP image embeddings.
0 has to reflect editing
targets involved in G. For quantitative evaluation, CLIP-
T [196] is used to measure the fidelity to textural prompt,

2) Semantic Fidelity: The edited image ze

JOURNAL OF LATEX CLASS FILES, VOL. 14, NO. 8, AUGUST 2015
TABLE 2: Summarization of representative works. We use abbreviations starting with “T” to notify editing scenarios: object
manipulation (TOM) / attribute manipulation (TAM) / spatial transformation (TST) / inpainting (TI) / style change (TSC) / image
translation (TIT) / subject-driven customization (TSDC) / attribute-driven customization (TADC). For conditions, we use abbreviations
starting with “G”: static text (GST) / instruction (GI) / natural image (GNI) / mask (GM) / user interface (GUI). For training-free
methods, we use abbreviations starting with “I” and “E” to denote inversion and editing algorithms respectively: tuning-based (IT) /
forward-based (IF) inversion, normal (EN) / attention-based (EA) / blending-based (EB) / score-based (ES) / optimization-based (EO)
editing. For training-based methods, we use abbreviations starting with “S” to indicate injection schemes: image concatenation (SIC) /
latent blending (SLB) / image adapter (SIA) / textual space adapter (STSA) / latent space adapter (SLSA).

6

Inversion
Algorithm

IT

IF

IT + IF

Editing Algorithm

Editing Scenario

Guidance Set

Method

Training-Free Approaches (Section 4, 5)

EN

EA

EB

ES

EN

EA

EB

ES

EO

EN
EA
EB
ES
EO

TOM + TAM
TSDC

TADC
TOM + TAM
TSDC
TOM + TAM
TI
TOM + TAM
TSDC
TOM + TAM
TOM + TAM

TAM
TI
TSC
TOM + TAM
TI
TST
TOM + TAM
TST

TIT
TOM + TAM
TSDC
TSC
TOM + TSDC
TI + TSDC
TST
TST

GST
GST

GST
GI
GST
GST/ GI
GST + GM
GST
GST
GST
GST

GST/ GNI
GNI + GM
GNI
GST
GST + GM/ GST + GNI + GM
GUI
GST
GST + GNI + GUI/
GNI + GUI
GST
GST/ GST + GM
GST
GST + GNI
GST + GNI
GST + GNI + GM
GNI + GUI
GM + GUI

Training-Based Approaches (Section 7)

[43], [44]
[38], [41], [42], [45], [46], [51], [53], [54], [55], [56], [57], [59],
[60], [61], [62], [63], [64], [204]
[39], [40], [47], [48], [49], [50], [205]
[83]
[65], [86]
[19], [101], [103] / [98]
[88]
[107]
[52]
[74], [75]
[16], [29], [32], [66], [68], [70], [71], [72], [76], [78], [79], [80],
[84]
[17], [69], [82], [89] / [33]
[87]
[90], [91]
[67], [95], [96], [99], [102]
[92], [93], [94] / [100]
[34]
[18], [30], [73], [104], [105], [106], [108], [111]
[109] /
[110]
[112]
[11], [114], [116], [117] / [118]
[115]
[36]
[81], [85], [206]
[206]
[113]
[35]

Editing Scenario

Method

TOM+ TAM

TI

TIT

TSDC

TADC

InstructPix2Pix [119]
MagicBrush [120]
HIVE [121]
InstructDiffusion [122]
Emu-Edit [123]
MGIE [124]
SmartEdit [125]
RIE [21]
Imagen Editor [126]
SmartBrush [127]
PowerPaint [128]
PbE [31]
ObjectStitch [129]
RIC [130]
PhD [131]
AnyDoor [20]

ControlNet [37]
T2I-Adapter [132]
SCEdit [133]
UniControl [134]
Cocktail [135]
Uni-ControlNet [136]
CycleNet [137]
CycleGAN-Turbo [138]
Taming [139]
InstantBooth [140]
E4T [141]
ProFusion [142]
FastComposer [143]
PhotoMaker [144]
Photoverse [145]
InstantID [146]
ELITE [147]
BLIP-Diffusion [148]
Domain-Agnostic [149]
UMM [150]
Subject-Diffusion [152]
Instruct-Imagen [153]
ArtAdapter [154]
DreamCreature [155]
Lee et al [156]

Guidance Set

GI
GI
GI
GI
GI
GI
GI
GI
GST + GM
GST + GM
GST + GM
GNI + GM
GNI + GM
GNI + GM
GST + GNI + GM
GNI + GM

GST
GST
GST
GST
GST
GST
GST
GST
GST
GST
GST
GST
GST
GST
GST
GST
GST
GST
GST
GST
GST
GI
GST
GST
GST

Injection Scheme

Data Source

SIC
SIC
SIC
SIC
SIC
SIC + SLSA
SIC + STSA
STSA
SIC
SLI
SIC
SIC + STSA
SLI + STSA
SIC + STSA
SIA
SIA + SLSA

SIA
SIA
SIA
SIA
SIA
SIA
SIA
SLI
STSA + SLSA
STSA
STSA
STSA
STSA
STSA
STSA + SLSA
SIA + STSA
STSA + SLSA
STSA
STSA
STSA
STSA + SLSA
SLSA
STSA
STSA
STSA

[1]
[207]
[1], [119], [121]
[207], [208], [209], [210], [211], [212], [213], [214]
[123]
[119]
[119], [120], [193], [208], [215], [216], [217]
[193], [215]
[214], [218]
[2]
[1], [214]
[214]
[2]
[219]
[214]
[213], [220], [221], [222], [223], [224], [225], [226], [227],
[228], [229], [230], [231], [232]
[37]
[1], [207]
[1]
[1]
[1]
[2]
[207], [214]
[233], [234]
[235], [236]
[140]
[236], [237], [238], [239]
[237]
[237]
[144]
[237], [238], [240]
[241]
[214]
[2], [5], [207], [214], [218]
[214], [242]
[2]
[1]
[151], [235], [238], [239], [243]
[1], [239]
[244], [245]
[156]

JOURNAL OF LATEX CLASS FILES, VOL. 14, NO. 8, AUGUST 2015

7

Fig. 3: Unified Framework. We present an example of object addition to illustrate the cooperation of two algorithm families within
proposed framework. Inversion algorithm Finv encodes source images Is into ΦI , and source prompt CI identifies original contents.
Editing algorithm Fedit employs ΦI and guidance set G to infer the edited image ze
0.

which computes the cosine similarity of image and text
embeddings from CLIP. Besides, directional CLIP similar-
ity [251] receives image pair along with source and target
descriptions, indicating the accuracy of editing direction.

3.5 Unified Framework

Current methods can be integrated in an unified framework, where
the editing process is divided into two primary algorithm families.
• Inversion Algorithm. Inversion algorithm Finv encodes source
images into ΦI , named inversion clue, which is used in editing
stage to reconstruct desired contents. The process is expressed as:

ΦI = Finv(SI , CI ),

(14)

dog with glasses” in Fig. 3. Formally, the goal of editing algorithm
Fedit is to generate the edited image:

ze
0 = Fedit(ΦI , G).

Specifically, Fedit intervenes the backward process as:

Fbw(zt, t, C | ΦI , G){ · },

(15)

(16)

where Fbw(zt, t, C | ΦI , G) demonstrates that backward process
is performed based on ΦI and G. Meanwhile, { · } represents the
manipulation of Fedit, which enhances both content consistency
and semantic fidelity. Significantly, control signals like mask or
numerical parameters from user interface are only processed in
{ · }, as they cannot be recognized by T2I model. Furthermore,
we also refer to the normal version of Fedit as F N orm

:

edit

where CI is the source prompt that identifies original contents. We
demonstrate different algorithms in the top of Fig. 3. Significantly,
Eq. 14 is also applicable to image condition, as users want to retain
certain contents from reference image in ze
0.
• Editing Algorithm. Through incorporating ΦI into the base
model according to different inversion methods, editing algorithm
then employs the variant version of CI in G to reconstruct
preserved contents and achieve the purpose, like “a dog” and “a

Fbw(zt, t, C | ΦI , G),

(17)

which indicates the absence of intervention.
• Cooperation of Inversion & Editing Algorithms. We illustrate
the cooperation of inversion and editing algorithms through a
simple case in Fig. 3. As shown in Fig. 3, other editing algorithms
outperform F N orm
in preserving appearance of the dog. For
example, blending-based algorithm fuses the text embeddings of
CI with target embedding and uses the blended features to guide

edit

JOURNAL OF LATEX CLASS FILES, VOL. 14, NO. 8, AUGUST 2015

8

ViCo [65]
Custom-Edit [81]
PhotoSwap [85]
DreamMatcher [86]

PnP [16]
MasaCtrl [17]
P2P [32]
StyleInjection [90]

Imagic [19]
PTI [67]
Forgedit [101]
DAC [103]

PTI [67]
BLD [92]
DiffEdit [96]
PFB-Diff [99]

DCO [52]
SINE [107]

DragDiffusion [35]

LEDITS++ [30]
SEGA [104]
Self-Guidance [109]
DragonDiffusion [110]

RDM [114]
Pick-and-Draw [115]
DDS [116]
CDS [117]

Fig. 4: Application of unified framework. We represent some studies from different tasks within our framework, like object / attribute
manipulation [16], [17], [19], [30], [32], [67], [67], [96], [99], [101], [103], [104], [107], [114], [116], [117], spatial transformation [35],
[109], [110], inpainting [92], style change [90], and customization [52], [65], [81], [85], [86], [115].

backward process, for achieving fidelity to both source image
and text guidance. Attention-based algorithm injects the attention
maps from source images to retain details of the dog.

With our proposed framework, users are able to combine
proper approaches to accomplish particular purposes. We illustrate
the inversion and editing algorithms of reviewed methods in
TABLE 2. It is worth noting that many of these studies [32],
[88], [102] employ multiple editing algorithms simultaneously.
For simplicity, we only category them based on the primary
technology they use. Fig. 4 presents several representative works
to illustrate the applicability of our framework in multiple tasks.

4 INVERSION ALGORITHM
In literature of GAN-based methods [252], [253], inversion refers
to the process that embeds natural image into latent space, and
the representation is fed to GAN for reconstruction. In this
section, we investigate the inversion algorithms in diffusion-based
models [38], [41], [66], [80] and categorize them into tuning-based
inversion and forward-based inversion, which are denoted as F T
inv
and F F
inv respectively. Fig. 3 illustrates the ideas of them.

4.1 Tuning-Based Inversion

In order to re-create source contents, a big family of works [36],
[38], [41] exploit the original training process of diffusion models
to implant source images into the generative distribution. Under
this paradigm, the goal of F T

inv is to solve:

(cid:104)

t , t, CI ) − ϵt∥2(cid:105)

Ezs

λt ∥εθ∪θI (zs

0∼p(SI ),t,ϵ

arg min
θI
where zs
0 is the source image sampled from SI . θI indicates
parameters to be updated and ∪ is union operation. Other terms are
the same with Eq. 13. Under this paradigm, ΦI = θI . In editing
time, methods load θI to the base model, and use variant of CI to
reconstruct preserved concepts.

(18)

,

According to Eq. 18 and the upper-left corner of Fig. 3, tuning-
based inversion algorithm optimizes all potential denoising paths
to reconstruct source images from arbitrary Gaussian noise. F T
inv
has following characteristics. 1. Since F T
inv optimizes numerous
denoising trajectories, it has considerable reconstruction ability.
2. Since methods based on F T
inv perform sampling from random
noise, they have high flexibility in terms of image layout. However,

it is accompanied by lengthy tuning time and may loss a certain
degree of generative capability due to one-shot or few-shot tuning.
Therefore, F T
inv is mostly used in content-free editing tasks [38],
[41], [55], [60], [205], with several cases in content-aware sce-
narios [19], [81], [101], [107], since the former requires higher
flexibility with lower demand in maintaining image structure
and low-level semantics. We mainly talk about the challenges
and corresponding solutions in content-free editing tasks, while
organizing these methods based on their tuning spaces.

4.1.1 Textual Space

For T2I models [13], [14], [181], text encoders [196], [197],
[254] are employed to extract representative features from text
prompt, facilitating the cross-modal computation to generate cre-
ative contents. Therefore, a research line intends to optimize
textual embedding (θI ) to complete different editing tasks [41],
[42], [43], [44]. However, restricted by parameter size, tuning
in textual space often leads to poor reconstruction performance.
As indicated in literature [47], [48], [255], textual embedding
tends to capture global semantic, while overlooking finer details.
Therefore, several studies [45], [46] extend ordinary space to
tackle the issue. In contrast, other methods [40], [48], [50] take
advantage of the characteristic and try to decompose entangled
attributes from images.
• Extension of Textual Space. A group of methods [41],
[42], [43], [44] explore the effectiveness of textual space in
distinct editing scenarios, while others [45], [46] make effort to
enhance the reconstruction ability through space extension. For
customization, Textual-Inversion (TI) [41] introduces a learnable
word embedding to represent the subject, and assigns a rare token
to it as identifier, like “sks”. Through constructing CI with the
rare token, such as “a photo of a <rare token>”, and applying
Eq. 18 on text-image pairs, TI preserves the subject identity. In
addition, DreamArtist [42] jointly optimizes positive and negative
embeddings [186] to alleviate overfitting issue of tuning on a
single image. Specifically, the negative embedding is used to
correct the mistake made by positive one. Other works [43], [44]
employ the technique in content-aware editing tasks. UniTune [43]
optimizes the embedding of CI . In editing stage, it concatenates CI
with target prompt to retain basic contents. Differently, HiPer [44]
optimizes the tail part of text embedding for better consistency,
and replaces initial pieces with target embedding.

JOURNAL OF LATEX CLASS FILES, VOL. 14, NO. 8, AUGUST 2015

Limited by the number of parameters, these methods fall
short in maintaining finer details. Based on StableDiffusion [13],
XTI [45] introduces extended textual conditioning space P+ to
alleviate underfitting issue. Different from TI [41], where a single
embedding is optimized, the method learns separate vector for
each U-Net layer [13]. Layer-wise embeddings facilitate to extract
multi-level features for better reconstruction. NeTI [46] further
expands P+ along time dimension. Specifically, it trains a projec-
tion network to map current denoising step and layer number to
word embedding. Meanwhile, the method appends nested dropout
layer [256] to last linear layer, which balances reconstruction
ability and editability through adjusting the truncation value.
• Extraction of Attributes. According to relevant studies [47],
[255], textual space prefers to capture in-domain features. Some
approaches [39], [47], [48] leverage this property to decompose
entangled attributes from a holistic concept. Since each denoising
stage is responsible for distinct semantics, ProSpect [47] intro-
duces a hypernetwork to infer the time-wise embedding. These
features capture dissimilar attributes, like materials and shape,
etc. Furthermore, MATTE [39] achieves the goal through a finer
approach. Similar with NeTI [46], it extends textual space in both
layer-wise and time-wise dimensions. In editing time, the method
uses a subset of embeddings to assemble different attributes.
Concept Decomposition [48] provides a more intuitive solution.
It uses a binary tree to represent concepts in distinct semantic-
levels. For each iteration, the method decomposes the concept
indicated in current node, through applying Eq. 18 on composited
child identifiers and images generated by parent embedding.

Compared with concrete visual contents, it’s more challenging
to extract implicit attributes from finite images. In this situation,
simply employing pixel-wise diffusion loss is insufficient. A hand-
ful of methods [40], [49] intend to learn the action from source
images. Since preposition in natural language represents the cor-
relation of different subjects, Reversion [40] exploits contrastive
loss to align the action embedding with sampled preposition
embeddings, while distancing it from other Part-of-Speech (POE)
words. From another perspective, Action-Disentangled Identifier
(ADI) [49] seeks for the action-related channels of word embed-
ding through calculating gradient difference between source and
auxiliary images, and only applies gradient descent to these key
parameters. Moreover, Lego [50] aims to extract more general
concepts from examplar images. It first assigns distinct tokens
and word embeddings for subject and the concept to be learned
respectively. In tuning process, CI for subject-only images only in-
clude “<subject token>”, while others add “<concept token>”
on this basis to indicate the injection of new attributes. Meanwhile,
inspired from Reversion, the method employs contrastive loss to
separate these embeddings in textural space.

4.1.2 Model Space
A big family of approaches [38], [53], [61] additionally update
modules from base model (θI ) to improve reconstruction ability.
For example, some works [19], [35], [101] optimizes both tex-
tural embedding and model parameters for content consistency
after non-rigid editing or local distortion. Other methods [38],
[54] enhance the details in customization. However, updating
numerous parameters gives rise to language drift [257], [258]
and catastrophic forgetting problems. That is, the model forgets
prior knowledge after fine-tuning. In addition, they also struggle
with disentangling unrelated contents, such as background, which
impairs the identity of edited subject. These overfitting phenomena

9

undermine editability in varying degrees. Regarding these issues,
several solutions are as follows.
• Prior Preservation Regularization. A group of works [38],
[51], [52], [53] regularize tuning process to maintain the prior
knowledge. As a pioneer work, DreamBooth [38] introduces class-
specific regularization dataset, which contains a certain number
of prior images that are generated through the original model.
it
By jointly tuning on regularized data and source images,
mitigates overfitting problem. Work from [51] further enhances the
regularization dataset through constructing sophisticated prompt
templates to create richer data. Instead of using fixed prior images
throughout tuning, DCO [52] proposes to reduce Kullback-Leibler
Divergence (KLD) in absence of regularized dataset. Borrow-
ing the idea from Direct Preference Optimization (DPO) [259],
which implicitly minimizes KLD of new policy and old one,
DCO fine-tunes the base model with prior preservation. In addi-
tion, to maintain intrinsic characteristics of personalized subject,
FaceChain-SuDe [53] regularizes to increase conditional proba-
bility p(Ccate|zt, t, CI ), where Ccate depicts the super-category of
customized subject. The novel regularization term encourages the
method to retain private properties from super-category.
• Efficient Fine-Tuning. Inspired from Parameter Efficient Fine-
Tuning (PEFT) [58], a research line [54], [57], [59], [205] op-
timizes a small set of parameters to accelerate inversion pro-
cess, while alleviating the overfitting issue. Several studies [54],
[56] identify critical parameters based on established metrics.
Custom Diffusion [54] verifies that the relative change of most
of parameters are small after tuning, except for cross-attention
modules. Therefore, the method updates projection weights of
key and value, while freezing other layers. From another per-
spective, Cones [56] determines important neurons by scaling
down their values and checking whether the diffusion loss is
reduced. Other works [57], [204] introduce additional parameters
into particular layers for efficient tuning. SVDiff [57] exploits
Singular Value Decomposition (SVD) for learning weight offsets
as ∆W = U ∆ΣV T , where ∆Σ is the change of singular value
matrix. LoRA [58] decomposes weight offsets into the production
of two low-rank matrices as ∆W=DU , while seeking for optimal
down matrix D and up matrix U . Moreover, ANOVA [59] pro-
poses a design space to inject LoRA modules for more efficiency.
• Disentanglement of Unrelated Semantic. Customization of
specific concept
like
background, or other objects, which impair the editability due to
concept coupling. To address the challenge, several works enhance
CI through crafted templates [51] or descriptive caption estimated
from multimodal model [101], [260] to include various concepts
indicated in the image. Essentially, these studies assume that the
generation model is capable for learning the correlation between
text token and image features while disentangling different con-
cepts in semantic space. Other approaches [61], [62] require binary
masks to separate visual elements in image space, which are
given by users or predicted from segmentation networks [213],
[261], [262]. For customizing multiple subjects from a single
image simultaneously, Break-a-Scene [61] only applies Eq. 18
inside masked regions, which excludes the effect of unrelated
contents. Meanwhile, the method further aligns the cross-attention
map of each subject with corresponding mask by minimizing
their discrepancy, which prevents attention leakage. Borrowing the
idea, Clic [62] intends to learn local concept from a holistic one.
Specifically, it further considers out-of-mask region for integration
of context information, and applies diffusion loss inside soft mask.

is often affected by irrelevant contents,

JOURNAL OF LATEX CLASS FILES, VOL. 14, NO. 8, AUGUST 2015

4.1.3 Image Adapter Space
Except for intrinsic parameters in base model, another family of
studies [36], [63], [65] perform inversion through tuning addi-
tional adapter network (θI ), which incorporates features of source
image into backward process. Since image and text features from
CLIP [196] are aligned in the joint space, some methods [36], [63],
[64] introduce projection network to map the image embedding
into textual space, and inject the features into diffusion model
through cross-attention modules. For transferring the style from
reference image to target one, InST [36] proposes an auxiliary
adapter based on multi-layer attention to extract global semantic
of style image. Other methods [63], [64] employ the adapter to
disentangle different visual components. DisenBooth [63] intro-
duces an multi layer perceptron (MLP) to extract background-
related features from CLIP image embedding, while the subject
identity is learned in original textual space. In addition, method
from [64] further learns pose-related features for finer disentan-
glement. Instead of using CLIP encoder, ViCo [65] leverages
native noise estimator to extract finer details from source image.
Specifically, the method injects learnable attention layers into base
model, where query is calculated from generating image, key and
value are from source images. The pixel-level mutual computation
makes ViCo outperform in identity preservation.

4.2 Forward-Based Inversion
The forward process in diffusion models naturally inverts image
into noise space, while backward process re-creates the input
based on this initial point. In absence of cumbersome test-
time tuning, the idea is widely studied and refined in numerous
studies [66], [70], [71], [75], [86], [115] to adapt various tasks.
Specifically, these methods purpose to reverse the fixed trajectory
/ path generated by forward process [12], [185] for reproducing
source image. Formally, intermediate noisy latents of inversion
and reconstruction paths in F F
(cid:2)zs,∗
(cid:2)zs,′

0 = zs
0,
T = zs,∗
T ,
(19)
where zs
0 is source image from SI . The superscripts ∗ and
′ indicate variables in inversion and reconstruction trajectories
respectively. θF represents method-related parameters [66], [70],
[80] for aligning zs,∗
t . For example, NTI [66] optimizes
“null-text” embedding (θF ) to minimize (cid:13)
t − zs,′
. The goal
of F F

, t, C∗)]T −1
t=0 ,
t+1, t + 1, CI | θF )(cid:3)0

= [Ff w(zs,∗
= (cid:2)Fbw(zs,′

inv are expressed as:

t+1
(cid:3)0
t=T −1

st. zs,∗
st. zs,′

and zs,′

(cid:3)T −1
t=0

(cid:13)zs,∗

(cid:13)
2
(cid:13)

t=T −1

,

t

t

t

t

inv is expressed as:
(cid:13)
(cid:13)zs,′
(cid:13)

− zs,∗
t

t|θF

(cid:13)
2
(cid:13)
(cid:13)

arg min
θF

, st. ∀t ∈ 0, ..., T − 1, zs,′

T = zs,∗
T ,
(20)
is related to θF . Specifically, F F
inv
(cid:1). For
T as initial point, while incorporating θF

T and θF , ie., ΦI = (cid:0)zs,∗

T , θF

where zs,′
indicates that zs,′
t
t|θF
encodes source image into zs,∗
editing, methods use zs,∗
to retain basic contents in final result.

According to Eq. 20 and top-right part of Fig. 3, methods
in this group only reconstruct a single denoising path. There are
several properties of F F
inv. 1. Since source image is encoded
in initial latent, the basic contents of image is preserved during
inv, F F
sampling. 2. In contrast to F T
inv does not change the output
distribution, thereby maintaining the generative capability of base
model. Therefore, this family is commonly exploited in content-
aware editing tasks, due to the requirement of retaining low-level
semantics. In this section, we categorize methods based on their
forward processes [12], [185].

4.2.1 DDIM Inversion

10

t

(cid:0)zs,∗

t−1, t(cid:1) to approximate εθ

Early works [32], [185], [187] employ the deterministic sam-
pling characteristics of DDIM [185] to invert real image, where
Ff w and Fbw in Eq. 20 are corresponding to F DI
f w and F DI
bw
respectively. As demonstrated in Eq. 6, since zs,∗
is inacces-
sible in DDIM inversion process, a common solution is using
, t(cid:1), which is nearly correct
(cid:0)zs,∗
εθ
t
under the assumption of infinitely small step. Nevertheless, ac-
cording to literature [66], [70], [74], above approximation often
causes considerable accumulated error when applying classifier-
free guidance [186] along with large guidance scale ω, leading
to poor reconstruction. Besides, since elements of noise map are
not independent from each other, which is not exactly the same
with training stage of diffusion model, ordinary DDIM inversion
often leads to the decline of editability. For widely used classifier-
free guidance strategy, above problems are unacceptable. In this
section, we focus on solutions of these issues.
• Approximation of Inversion Trajectory. To alleviate accu-
mulated error, several methods [66], [70] intend to approximate
the inversion trajectory. A group of works [66], [67], [68], [69]
introduce learnable parameters (θF ) to reduce the difference of
zs,∗
t . Null-Text Inversion (NTI) [66] is the first method to
t
take the issue into account for real image editing. For addressing
the degradation of editability caused by high ω, the inversion
trajectory is generated by setting ω = 1 in classifier-free guid-
ance. For preventing the reconstruction trajectory to deviate from
inversion path, the method optimizes the “null-text” embedding ∅
in each step by minimizing ||zs,∗
is obtained
with large ω. In contrast, Prompt Tuning Inversion (PTI) [67]
instead optimizes text embedding, which is interpolated with
target embedding in editing time. Different from these methods,
StyleDiffusion [68] encodes the error into value matrices of cross-
attention modules for better consistency. For non-rigid editing,
KV Inverson [69] optimizes feature offsets of keys and values in
self-attention modules as well as corresponding weight factors. In
editing time, keys and values of generating image are summed
with learned ones, to maintain the basic content.

t ||2, where zs,′

t − zs,′

and zs,′

t

In addition, some approaches [70], [71], [108] aim to avoid
the time-consuming optimization process in above methods [66],
[67], [69], while inheriting their reconstruction ability. Negative-
Prompt Inversion (NPI) [70] assumes that model has similar
noise predictions in adjacent steps. Under this assumption, the
method verifies that optimized “null-text” embedding in NTI [66]
is equivalent to source embedding in each step. Benefiting from the
approximation, the method circumvents cumbersome optimization
and save the inference time. Based on NPI, ProxEdit [71] further
constrains the difference between conditional and unconditional
terms in semantic-unrelated region for better consistency.

t

t = f (zi

t), i = 0, 1, .., N , where z0

Other works [72], [73] tackle the problem by solving zs,∗
as
the fixed point of forward function under contractive assumption:
t = f (zs,∗
zs,∗
t ), where f is the right-hand term of Eq. 6. In
each step, Fixed-point Inversion (FPI) [72] performs F DI
f w for N
times as zi+1
t = zN
t−1 and
superscript s, ∗ is omitted for brevity. The operation stops when
the difference of zi+1
t is small enough or the number of
iterations reaches upper bound. Moreover, Accelerated Iterative
Diffusion Iteration (AIDI) [73] further accelerates the convergence
through proposed variant of Anderson acceleration algorithm.
• Exact DDIM Inversion. Instead of simulating the forward
trajectory, another research line [29], [74], [75] establishes exact

and zi

t

JOURNAL OF LATEX CLASS FILES, VOL. 14, NO. 8, AUGUST 2015

t

DDIM inversion. Inspired from normalizing flow models [263],
[264], EDICT [74] reformulates DDIM processes and tracks
two associated noisy variables in each step during inversion,
which can be exactly derived from each other in sampling time.
Bi-Directional Integration Approximation (BDIA) [75] further
accelerates the process by reducing number of neural function
evaluations (NFE). Specifically, the method establishes the relation
of current noisy latent and several preceding ones in backward
step, and reverses the equation to get exact inversion process.
From a more intuitive perspective, PnP Inversion [76] computes
and stores the difference of zs,′
t and zs,∗
for each t, which is added
to noisy variable in editing time.
• Improvement of Editability. For ordinary DDIM inversion
trajectory, noise maps estimated in middle steps do not satisfy
the statistical characteristics of pure Gaussian noise, resulting
in poor editability. To address the challenge, pix2pix-zero [18]
and it’s following work [77] introduce auto-correlation loss to
guide the inversion process, which regularizes the predicted noise
to prevent falling out of distribution. From another perspective,
works from [68], [78] refine the correspondence of text token
and image features in cross-attention map to correct inaccurate
semantic alignment. Based on NTI [66], DPL [78] introduces
additional loss terms in each denoising step. Specifically, these
constraints are introduced to reduce the cosine similarity of cross-
attention maps from different visual components, which alleviate
attention leakage and enhances the editability.

4.2.2 DDPM Inversion

Another group of methods [30], [79], [80], [105], [180] explore
the property of DDPM inversion space. These methods simply use
F DP
f w to inject randomness into image without noise estimation.
Since the noise map of each step complies Gaussian distribution,
these approaches outperforms in editability, while saving com-
putation. Due to the indeterministic nature of DDPM processes,
some studies [79], [80] make effort to resist the degradation of
reconstruction ability caused by injected randomness. To tackle
the issue, DDPM Inversion [80] encodes the difference of zs,′
t and
zs,∗
bw given in Eq. 3. Since the
t
randomness map (θF ) contains rich visual information, the method
can faithfully re-create source contents during modification, while
providing high editing flexibility.

into randomness term from F DP

5 EDITING ALGORITHM

As the remaining part of proposed unified framework, editing
algorithm Fedit aims to generate final edited image based on ΦI
and G. The normal solution illustrated in Eq. 17 directly incor-
porates ΦI to base model and performs sampling process [12],
[185] under the guidance from G. It is a common practice in early
works [41], [43], [44], [180] and especially for content-free editing
tasks [40], [50], as evident in TABLE 2. However, according to
Fig. 3, F N orm
lacks fine-grained control on final images and fall
short in achieving both content consistency and semantic fidelity.
Besides, some modalities like mask and numerical input from user
interfaces are difficult to process by T2I models. To address these
challenges, numerous studies [19], [32], [110], [116] intervene the
ordinary backward process, as formalized in Eq. 16. We catego-
rize current methods into four groups: Attention-Based Editing,
Blending-Based Editing, Score-Based Editing and Optimization-
Based Editing, and denote them as F Attn
and

edit , F Blend

, F Score
edit

edit

edit

11

Fig. 5: Attention-Based Editing. Illustrated methods are [17],
[32]. We use red and green colors to represent source and target
prompts respectively. The superscripts s and t denote attention
features from source and editing images. A(·) in (b) indicates the
computation of attention map.

F Optim
respectively. The principles of these approaches are illus-
edit
trated in bottom of Fig. 3. It’s worth noting that users can use these
methods in combination to leverage their different characteristics,
thereby gaining better performance. In this section, we primarily
discuss the mechanisms and properties of these ideas, offering a
reference for algorithm selection in various editing tasks.

5.1 Attention-Based Editing

A big family of methods [16], [17], [32], [33] achieve finer
control over the final outcome through manipulating attention
mechanisms. Formally, the process of F Attn
edit

is expressed as:

zt−1 = Fbw(zt, t, C | ΦI , G)(cid:8)At, Vt ← ˆAt, ˆVt

(cid:9),

(21)

Where the item inside braces represents the replacement of at-
tention map At and value Vt with altered ones: ˆAt and ˆVt. We
present several representative works in Fig. 5 to demonstrate their
manipulation approaches in different scenarios. Due to the dissim-
ilar properties of cross-attention and self-attention, we separately
discuss them in following.

5.1.1 Manipulation in Cross-Attention Mechanism
For T2I models [13], [14], cross-attention enables the communica-
tion between image features and text embedding, bridging the gap
between natural language and visual content. Specifically, in cross-
attention, attention map indicates the correlation of text token and
image region, while value identifies semantic content. Next, we
introduce several manipulation schemes.
• Injection of Cross-Attention Features. A group of studies [32],
[81] intend to inject cross-attention map or value from other
sources into backward process for fine-grained controllability in

JOURNAL OF LATEX CLASS FILES, VOL. 14, NO. 8, AUGUST 2015

semantic layout. Prompt-to-Prompt (P2P) [32] employs attention
maps from reconstruction path ( ˆAt) to manipulate corresponding
ones in editing path for various purposes. Several examples of
object manipulation are illustrated in Fig. 3 and Fig. 5. Through
injection, while keeping value from editing prompt, the method
maintains the basic structure from source image. Based on P2P,
Custom-Edit [81] combines ideas from both tuning-based [54] and
forward-based inversion methods [66] to replace the object with
reference one given in examplar image. Specifically, the method
performs the same injection strategy from P2P, while using the
identifier token of personalized object in target prompt to achieve
object replacement. Object-Shape Variation [82] proposes prompt-
mixing to adjust the shape of object, while keeping other elements
unchanged. Specifically, it injects value from another prompt ( ˆVt)
in middle denoising stage, which is responsible for modifying the
shape-related semantic.
• Adjustment of Attention Score. In cross-attention map, acti-
vation magnitude reflects the effect extent of each text token. A
group of methods [32], [83] leverage the property to adjust the
influence of target words in edited image. For example, P2P re-
weights attention score of object token to control it’s existence.
Since high attention score in irrelevant region often degrades the
quality, FoI [83] exploits the idea for preventing over-editing issue.

5.1.2 Manipulation in Self-Attention Mechanism

Self-attention captures spatial correlation in attention map, and
enhances communication between image tokens belonging to the
same semantic, which accelerates the process of completing a
holistic concept. Similar with injection scheme of cross-attention,
some methods [16], [84], [85], [86] leverage attention map or
value from other trajectories to edit in a finer approach. For ob-
ject replacement, Plug-and-Play (PnP) [16] replaces self-attention
maps with ones from reconstruction path ( ˆAt) to keep image lay-
out. Free-Prompt Editing (FPE) [84] investigates the effectiveness
of self-attention in text-guided image editing tasks, while boosting
the performance in several scenarios through attention injection.
For retaining details of customized subject, DreamMatcher [86]
uses warped value from reference path ( ˆVt) to spatially align self-
attention map and value from different sources.

In addition, other methods [17], [34], [87], [88] manipulate
self-attention map locally to refine the spatial correspondence.
Among them, TF-ICON [87] merges self-attention maps from
input images, to achieve harmonious image composition. HD-
Painter [88] adjusts attention score to prevent the influence from
irrelevant pixels over inpainted region. Similarly, for layer-wise
editing, DesignEdit [34] uses the idea to get the clean background
through constraining the activation values in object area.

Another line of research [17], [33], [89], [265] queries to
other contexts for controlling the appearance. As demonstrated in
Fig. 5, MasaCtrl [17] introduces mutual self-attention mechanism
to achieve non-rigid editing, where key and value are sourced from
reconstruction path. By querying to reference context, MasaCtrl
maintains object appearance while complying non-rigid guidance,
such as change of pose or action. Furthermore, due to the imper-
fect reconstruction of ordinary DDIM inversion space [66], [70],
TIC [89] boosts the performance by directly utilizing the features
from inversion trajectory. Inspired from mutual computation, work
from [33] proposes cross-image attention for appearance transfer
between subjects with similar semantic (like zebra and horse),
where key and value are calculated from appearance image.

12

Fig. 6: Blending-Based Editing. Illustrated methods are [92],
[101]. We use red and green colors to represent source prompt
and editing target respectively.

Similarly, other works [90], [91] leverage the idea for style change,
and obtain key and value from style image.

5.2 Blending-Based Editing

A number of methods [19], [87], [92], [98], [103] represent source
image and editing target in the same space, while seeking for
optimal intermediate state that retains desired contents and reflects
purpose simultaneously. F Blend

is formalized as:

edit

zt−1 = Fbw(zt, t, C | ΦI , G)(cid:8)ft ← αf src

t + βf tgt

t

(cid:9),

(22)

where the item inside braces indicates the fusion of f src
and
f tgt
using respective blending factors α and β. ft is blended
t
features [19], [92] or parameters [103] specified in methods. In
this section, we organize methods based on their blending spaces,
and illustrate several representative works [92], [101] in Fig. 6.

t

5.2.1 Blending in Spatial Space
Blending in spatial space is a common practice for compositing
visual elements into a single image, which assembles the contents
from source image and generating one for local editing. Based on
multi-step backward process, a group of works [93], [99], [100]
explore to blend diffusion features for harmonious results.
• Blending in Noisy Latent Space. According to literature [16],
[17], noisy latent encodes spatial characteristics of the generating
image, like appearance and structure. In this situation, f src
and
f tgt
represent for intermediate noisy variables from source and
t
generating images respectively. Some methods [87], [92], [96] use
either the user-provided mask [92], [93] or estimated one [32],
[82], [95], [96], [98] to employ blending. For inpainting task,
users require to provide mask condition to indicate the interesting
region. Borrowing the idea from previous work [246], Blended
Latent Diffusion (BLD) [92] blends noisy latents from editing
path and DDPM forward trajectory of source image, as depicted in
top of Fig. 6. Moreover, High-Resolution Blended Diffusion [93]
further improves the quality though super-resolution model. Mean-
while, similar with RePaint [247], it applies blending process and

t

JOURNAL OF LATEX CLASS FILES, VOL. 14, NO. 8, AUGUST 2015

Eq. 1 iteratively in each denoising step, resulting in more harmo-
nious and consistent result. In addition, Differential Diffusion [94]
allows users to provide change map, which presents the editing
strength in each location for smooth inpainting. Specifically, in-
stead of using fixed mask, the method calculates dynamic blending
factors according to current step and control map, adjusting the
fusion smoothness for higher coherency. DreamEdit [206] exploits
the idea to inpaint customized subject into designated area.

Recently, some methods [34], [95] blend the noisy latents
from multiple trajectories, to assemble different contents. Since
the optimal inversion step of each target is dissimilar, OIR [95]
constructs multiple editing paths accordingly and fuse them to
integrate their effects in final image.

Other methods [17], [32], [82], [96], [98] leverage the idea to
prevent methods modifying semantic-unrelated content. Some of
these works [17], [32] use cross-attention map to estimate editing
region. Another line of research [71], [96], [97] predicts based
on the difference of noise maps, where elements below a certain
threshold stand for the region to be preserved. To avoid over-
editing issue in object replacement, DiffEdit [96] computes the
discrepancy of estimated noises that are guided by source and
target prompts respectively to infer the blending map. Since back-
ground pixels make little change in terms of noise value, the map
coarsely indicates editing area. Differently, other methods [71],
[97] compute the divergence of conditional and unconditional
terms to identify fusion factors.
• Blending in Layer-Level Feature Space. Instead of blending
noisy variables, another group of methods [17], [82], [86], [87],
[99], [100] operate in layer-level feature space for more seamless
and coherent result. PFB-Diff [99] introduces blending modules
to fuse the features from certain transformer blocks for object
replacement. Some of other methods [17], [82] fuses self-attention
features for local modification. For example, MasaCtrl [17] blends
the features from editing and reconstruction paths to preserve
the background content. For zero-shot customization, Tuning-
Free Image Customization [100] blends output of self-attention
modules from different trajectories with time-variant blending
factors to combine scene image and personalized subject.

src and f t
tgt

5.2.2 Blending in Semantic Space
Another study line [19], [67], [101], [103] represents f t
in the semantic space for highly flexible editing.
• Blending in Textual Space. Since textual embedding en-
compasses rich information, some approaches [19], [67], [101]
encode the source image into textual space, and blend it with
the target embedding. For non-rigid editing, Imagic [19] first
inverts the input through tuning the embedding of target prompt
with finite steps. This prevents the target embedding deviating
far from it’s original value,
thereby keeping linear property.
The method then optimizes parameters from backbone network
to improve consistency, which is not satisfied in first step. In
editing time, Imagic interpolates updated target embedding and
it’s original value to get final result. In contrast, Forgedit [101]
jointly optimizes the source embedding and base model for train-
ing efficiency. As demonstrated in Fig. 6, through merging the
source and target embeddings, Forgedit exhibits a good balance
in content consistency and semantic fidelity. Borrowing the idea
from NTI [66], PTI [67] optimizes the source embedding to correct
imperfect DDIM inversion space [66], which is interpolated with
target embedding in editing time. From another perspective, since
denoising stages are responsible for distinct visual contents [32],

13

[47], [82], work from [102] seeks for optimal blending factors in
each step through applying semantic and content losses [251],
[266] on editing image, balancing the ratio of preserved and
modified contents.
• Blending in Parameter Space. A handful of studies [101],
[103] operate in parameter space. For mitigating the overfitting
issue caused by tuning on a single image, Forgedit replaces a part
of modules with corresponding ones from original model to pre-
serve generative capability. Inspired from counterfactual inference
framework, Doubly Abductive Counterfactual (DAC) [103] opti-
mizes LoRA [204] modules to encode source image and editing
target. By adjusting the weight factor, DAC makes a equilibrium
between modification and preservation of source contents.

5.3 Score-Based Editing

For image generation, conditional input endows model with the
controllability of created contents [187], [187]. From score-based
perspective, conditional score function can be extended to follow-
ing equation under the assumption of independence.

∇zt log pt (zt | C1, C2, ..., CNc) ∝∇zt log pt (zt)

+ ΣNc

√

+ ΣNc

is formalized as:

i=1∇zt log pt (Ci | zt) ,
(23)
where Nc is the number of conditions, and log pt (Ci | zt)
could be modeled by classifier-guidance [187] or classifier-free
guidance [186]. The score-based perspective inspires many stud-
ies [104], [107], [110] to gather information from auxiliary distri-
butions, providing directional guidance for distinct editing targets.
F Score
edit
zt−1 = Fbw(zt, t, C | ΦI , G)(cid:8)εθ ← −

1 − ¯αt(∇zt log pt (zt)
i=1ωi∇zt log pt (Ci | zt))(cid:9),
where the item inside braces represents the noise map is calculated
by aggregating effects from multiple conditions and transforming
the score to noise through Eq. 11. ωi is guidance scale. We
categorize the methods based on the origin of ∇zt log pt (Ci | zt),
and present several representative works in Fig. 7.
• Multi-Noise Guidance. A group of works [30], [104], [105],
[106] aggregate multiple noise estimates from distinct
text
prompts to achieve multi-target editing, where ∇zt log pt (Ci | zt)
is calculated through εθ(zt, t, Ci) − εθ(zt, t, ∅) based on Eq. 11
and Bayes rule. For each editing target,. SEGA [104] and it’s
following works [30], [105] calculate conditional terms to inject
or remove the designated concept in source image. The process
is demonstrated in the top of Fig. 7. Furthermore, since image
patches have different responses to each editing target, these
methods compute patch-level guidance scale accordingly. Through
multi-noise guidance, they accomplish several goals in a single
backward process.
• Multi-Expert Guidance. Since diffusion models fine-tuned
on different datasets have dissimilar domain knowledge, several
methods [52], [107] aim to inherit generative capacities from
multiple experts. In order to avoid overfitting issue of tuning
on a single image, SINE [107] employs two generation models.
As illustrated in the middle of Fig. 7, it first performs tuning-
based algorithm [38] to invert source image, and then integrates
conditional terms estimated from fine-tuned model and original
one to simultaneously achieve consistency and semantic fidelity.
Similarly, for alleviating language drift and catastrophic neglecting
issues in customization, DCO [52] introduces reward guidance to
combine noise maps from base model and customization expert.

JOURNAL OF LATEX CLASS FILES, VOL. 14, NO. 8, AUGUST 2015

14

Fig. 7: Score-Based Editing. Illustrated methods are [104], [107],
[109]. We use red and green colors to represent source prompt and
editing target respectively. The superscripts 1, 2 of logpt(Ci | zt)
in (b) indicate that they are predicted by different networks. In
(c), the small image next to logpt(C | zt) represents the energy
function of object translation.

• Energy Function Guidance. Borrowing the idea from energy-
based models [11], which assign low energy to in-distribution
data, another research line [88], [108], [109], [111], [112], [113]
simulates log pt (Ci | zt) through established energy function and
steers the editing direction to reduce system energy. For exam-
ple, NMG [108] designs energy function as the difference of
noisy latents from inversion and editing trajectories to prevent
over-editing issue. Benefiting from the encoded structure and
appearance information in diffusion features, several works [109],
[110], [111], [112] intend to provide spatial guidance. For spatial
transformation, Self-Guidance [109] elaborately devises energy
function for each scenario. An example for translation is depicted
the method minimizes the
in bottom of Fig. 7. Specifically,
energy through aligning the object characteristics before and after
transformation based on cross-attention maps and local features,
which are responsible for location and appearance respectively.
Similarly, DragonDiffusion [110] maximizes cosine similarity of
image features inside transformation-related regions. In addition,
MagicRemover [111] refines the idea in object removal task. By
constraining the activation of cross-attention map, it erases the
target from source image. FreeControl [112] leverages the idea in
image translation. It constructs energy functions for both structure
and appearance guidance to maintain the layout from source image
while generating finer details.

5.4 Optimization-Based Editing

Similar with supervision learning, a family of works [35], [114],
[116] construct proper objectives to guide editing process. Sig-
nificantly, the optimized parameters could be any variables that
influence noise estimates, such as network parameters [267], text

Fig. 8: Optimization-Based Editing. Illustrated methods in (a)
and (b) are [114], [115], and (c) demonstrates the underlying logic
of editing based on score distillation loss [22]. We use red and
green colors to represent the constraints from source image and
editing target respectively. ˆz0(ze
t ) in (a) denotes the predicted
clean image based on ze
in (b) originates from template
trajectory that is generated with random noise and target prompt.
The red border in (c) indicates ze
0 is initialized by source image.

t . zlay

t

embedding [102], noisy latent [268], and so on [269], [270].
Among them, we focus on studies that update zt due to the wide
applicability. In our discussion, F Optim

is expressed as:

edit

zt−1 = Fbw(zt, t, C |ΦI , G)

i=1

edit

(cid:8)zt ← [zt − st∇ztLo]Nt

(cid:9), st. t ∈ τ,
(24)
where the item inside braces indicates zt is replaced with updated
one that is optimized with Lo for Nt iterations. st is gradient
(cid:3) is the subset of time series, which
scale. τ = (cid:2)τ1, τ2..., τdim(τ )
is specified in methods. Since both F Optim
and methods based
on energy function [109], [110], [113] aim to minimize the loss or
energy, they exhibit similar characteristics. Some representative
approaches [115], [116], [268] are shown in Fig. 8, and we
organize these methods based on their optimization objectives.
• Optimization under Image-Level Loss. Several methods [102],
[114], [268] use training objectives [196], [249], [251], [266] that
are commonly used in image space to preserve maximal amount
of details while complying with the guidance. Early works [102],
[267] necessitate applying a intact backward process to get edited
image. Different from these works, as demonstrated in top of
Fig. 8, some studies [114], [268] perform image-level loss on
predicted clean image, due to it reflects coarse visual content. For
object replacement, Region-Aware Diffusion Model (RDM) [114]
computes CLIP loss [196] between predicted image and target
text, while confining the change of semantic-unrelated region
through content loss [249] to optimize current latent.
• Optimization under Feature-Level Loss. Another line of
method [35], [115], [269], [271] establishes feature-level con-
straints for special editing purposes. To achieve local deformation

JOURNAL OF LATEX CLASS FILES, VOL. 14, NO. 8, AUGUST 2015

with the guidance of point dragging [272], DragDiffusion [35]
builds spatial objectives to optimize initial noisy latent. Like
in GAN-based counterpart [272], DragDiffusion alternately per-
forms motion supervision and point tracking in each iteration.
Specifically, motion supervision constrains the difference between
features of original point and the next moving point, where the
gradient encourages the correct deformation in noisy variable. Af-
ter moving all points to corresponding destinations in initial latent,
the sampling process can generate deformed image. For zero-shot
customization, Pick-and-Draw [115] proposes to minimize the
optimal transport cost of features from generating and reference
images in each denoising step, ensuring appearance consistency
with personalized subject. Besides, the method further introduces
the attention loss [61], [78] to align with cross-attention maps from
template image that is generated under text guidance, providing
high flexibility in controlling image layout. The process of the
method is illustrated in middle of Fig. 8.
• Optimization under Score Distillation Loss. Borrowing the
idea from Score Distillation Loss (SDS) in 3D realm [22], a group
of methods [116], [117], [118] directly perform optimization on
[22] calculates SDS as conditional
editing image. Specifically,
diffusion loss using the pseudo image created from generator
(NeRF [273]) and updates generator’s parameters through gradient
descent. Essentially,
this loss aligns the distributions of base
model [13] and image generator under specific text condition. For
image editing [117], [118], as demonstrated in bottom of Fig. 8,
the generator is treated as editing image, which is initialized with
source image for consistency. Since directly applying SDS is prone
to cause blurry results with loss of details, Delta Denoising Score
(DDS) [116] decomposes SDS gradient to desired and undesired
components separately, where the latter causes unwanted artifacts.
Meanwhile, it argues that the undesired term can be modeled
as the SDS gradient from source image. Therefore, the method
substracts the undesired gradient from total one for high-quality
results. Based on DDS, CDS [117] further introduces Contrastive
Unpaired Translation (CUT) loss for structure consistency. In
addition, Ground-a-Score [118] enhances the idea to support
multi-region editing. It applies DDS loss on designated image
areas to only optimize local pixels and keep others unchanged.

6 DESIGN SPACE WITHIN UNIFIED FRAMEWORK
In this section, we summarize the properties of each editing algo-
rithm and provide a design space within the proposed framework.
To this end, we conduct two experiments. The first one illustrates
the applications of different combinations of inversion and edit-
ing algorithms in multimodal-guided editing tasks. The second
experiment compares state-of-the-art methods to demonstrate the
strengths and weaknesses of distinct combinations in various
text-driven editing scenarios. Our experiments are conducted on
NVIDIA A100 GPUs, and use the pre-trained weights from
StableDiffusion V1.5 [13].

6.1 Applications in Multimodal-Guided Editing

In following, we summarize the characteristics of each editing
algorithm and present evaluated results in Fig. 9 - Fig. 12 to
illustrate the applicable scenarios of each combination. The data
for evaluation are sourced from [19], [33], [38], [54], [237].
• Attention-Based Editing. Methods based on F Attn
edit manipulate
attention maps or value in editing path, offering flexible control
inv + F Attn
over the image layout and object appearance. (ii). F T
edit .

15

Fig. 9: Combination with attention-based editing. Evaluated
methods are F T
inv: [85].

inv: [17], [33], [66] and F T

inv: [86], F F

inv + F F

Fig. 10: Combination with blending-based editing. Evaluated
methods are F T

inv: [66], [92] and F T

inv: [101], F F

inv: [206].

inv + F F

Fig. 11: Combination with score-based editing. Evaluated meth-
ods are F T

inv: [30], [110].

inv: [107], F F

Fig. 12: Combination with optimization-based editing. Evalu-
ated methods are F F

inv: [117] and F T

inv: [35].

inv + F F

inv + F F

inv + F Attn

edit . Some studies

[65], [86] employ mutual self-attention
For customization tasks,
for enhancement of subject details. (ii). F F
edit . Numerous
methods [16], [32], [66], [71] inject attention maps from source
image to control the semantic layout of the edited image. Other
works [17], [33], [89], [91] use mutual self-attention to control the
object appearance in tasks like non-rigid editing and appearance
inv + F Attn
transfer. (iii). F T
[81], [85]
simultaneously employ tuning-based and forward-based inversion
approaches to inject image conditions into the source image, such
as replacing the object in source image with customized subject.
We select [17], [33], [66], [85], [86] as the evaluated methods of
above combinations and present the results in Fig. 9.
• Blending-Based Editing. Methods based on F Blend
represent
source image and editing targets in the same space for blend-
ing, achieving both content consistency and semantic fidelity.
Specifically, spatial space blending assembles the contents from
different sources into a single image harmoniously, while semantic

edit

JOURNAL OF LATEX CLASS FILES, VOL. 14, NO. 8, AUGUST 2015

16

edit

edit

edit

edit

inv + F F

inv + F Blend

inv + F Blend

space blending enables highly flexible editing to address various
tasks under the same paradigm. (i). F T
. For content-
aware editing tasks, works from [19], [101] use inversion-based
algorithms to embed source image into textual space, where the
textural embedding is used to blend with target embedding. (ii).
F F
inv +F Blend
. Some studies [17], [66], [92], [93] blend diffusion
features to achieve local editing, such as avoidance of over-editing
or inpainting. (iii). F T
. Work from [206]
combines tuning-based and forward-based approaches to insert
customized object into the specified location of source image. We
select [66], [92], [101], [206] as the evaluated methods of above
combinations, and present the results in Fig. 10.
• Score-Based Editing. Methods based on F Score
guide the
editing process by maximizing the posterior probability of each
editing target. The posterior distributions could be modeled using
noise estimates from distinct conditions or experts, or through
manually constructed energy functions. (i). F T
. Some
studies [52], [107] combine the predicted noise from updated
and pre-trained models for preserving details in source image
and maintaining generative capability. (ii). F F
. Works
from [30], [104], [105] combine the predicted noises from dif-
ferent text prompts to achieve multiple subtle adjustments in a
single backward process. In addition, some methods [109], [110]
construct energy functions to handle various control signals, and
achieve fine-grained modification of image layout, object shape, or
appearance. We select [30], [107], [110] as the evaluated methods
of above combinations, and present the results in Fig. 11.
• Optimization-Based Editing. Similar to approaches using en-
ergy functions, methods based on F Optim
guide the editing direc-
inv + F Optim
tion by minimizing optimization objectives. (i). F F
.
In content-aware tasks, works from [114], [115], [117] ad-
just image content through introducing several loss terms for
achieving fidelity to both source image and editing targets. (ii).
inv + F F
F T
. To preserve details of the source content
edit
[35] employs test-time tuning to avoid
after local distortion,
instability. We select
[35], [117] as the evaluated methods of
above combinations, and present the results in Fig. 12.

inv + F Optim

inv + F Score

inv + F Score

edit

edit

edit

edit

6.2 Comparison in Text-Driven Editing

Next, we select several text-driven editing scenarios from content-
aware and content-free tasks to compare the performance of
advanced methods in different combinations. The evaluation data
are sourced from [19], [32], [38], [54], [110]. Specifically, we
adjust the pivotal parameters for each method and present their
best results in Fig. 13 and Fig. 14.
• Evaluation in Content-Aware Editing. For content-aware
editing tasks, we mainly consider following scenarios: object
manipulation, attribute change, and style change. The evaluation
results are shown in Fig. 13. Specifically, we include some
challenging cases, such as multi-target editing (rows 2, 7, 9 in
Fig. 13) and instances with significant modification in image
structure (rows 4, 5 in Fig. 13) to assess the effectiveness of
each method. In following, we annotate F blend
edit with different
superscripts to indicate specific blending space (sp, se for spatial
and semantic spaces respectively). The chosen combinations and
corresponding methods in this experiment are listed as below.
inv + F Blend,se
(i). F T
inv + F Score
.
SINE [107]. (iii). F F
edit . NTI [66] and MasaCtrl [17].
Specifically, MasaCtrl is used for evaluating non-rigid editing, as
demonstrated in rows 10 and 11 of Fig. 13. In this setting, we

. Forgedit [101]. (ii). F T

inv + F Attn

edit

edit

inv +F Attn

edit +F Blend,sp

comment out the source code related to spatial space blending.
(iv). F F
. NTI and MasaCtrl. In this setting,
we maintain the original code of each method. (v). F F
inv +F Score
.
LEDITS++ [30]. (vi). F F
. DDS [116]. The results
of F F
inv + F N orm
are also presented in the first column as the
baseline. Next, we elaborate our analysis of the experiment results.

inv + F Optim

edit

edit

edit

edit

1) For content consistency, methods using tuning-based inver-
sion [101], [107] or mutual self-attention [17] outperform in
retaining details of edited object, such as the cat in rows 1 and
2 (column 2, 3), and non-rigid editing case in row 10 (column
2, 4, 5). Among them, Forgedit [101] and SINE [107] exhibit
a potential risk of overfitting due to the one-shot tuning
process (partial examples in rows 10, 11). Moreover, most
methods change the visual elements that are not related
with editing, like image layout or background. In contrast,
NTI [66] outperforms in structure maintenance, while the
additional spatial space blending retains background content,
as demonstrated in some object addition scenarios (rows 3,
4) and local style change (row 12).

2) From the perspective of semantic fidelity, the selected meth-
ods perform well in most examples. For multi-target editing,
LEDITS++ [30] achieves the goal in a convenient and effi-
cient fashion with the aid of multi-noise guidance. However,
Forgedit [101] based on semantic space blending exhibits in-
sufficient generation in some cases (row 2). In scenarios with
significant layout modification, such as adding or removing
the large objects in source image (rows 4, 5), methods using
tuning-based inversion approaches [101], [107] demonstrate
better flexibility.

3) For the adjustment of method-related parameters, DDS [116]
outperforms other methods in terms of user-friendliness.
Other methods require to seek for optimal parameters [17],
[30], [66], [101], [107] or rely on the choice of random
seed [101], [107] in some challenging scenarios.

We conduct comprehensive evaluation on advanced methods
using our own dataset to quantitatively access their performance
across various scenarios. Unlike publicly available datasets [19],
[76], [178], our dataset includes numerous challenging scenarios,
such as multi-target editing and situations with substantial influ-
ence on semantic layout. The details of dataset and the quantitative
results are presented in supplementary materials.
• Evaluation in Content-Free Editing. For content-free edit-
ing tasks, we mainly consider the subject-driven customization.
Fig. 14 enumerates multiple scenarios for evaluation, such as
change of background, interaction with objects, pose variation and
style change. The chosen combinations and corresponding meth-
inv + F Attn
ods in this experiment are listed as following. (i). F T
edit .
DreamMatcher [86]. (ii).F T
. Our implementation.
Since DCO [52] belonging to this category is based on Sta-
bleDiffusionXL [181], we provide a similar solution using Sta-
bleDiffusion [13]. Specifically, we employ the pre-trained models
fine-tuned with class-prior preservation loss [38] and combine the
estimated noises of customization expert and original model like
in DCO. We also present the results of F T
in the first
and fourth columns as the baseline. We present our analysis of the
experiment results as below.

inv + F Score

inv + F N orm

edit

edit

1) For content consistency, as shown in Fig. 14, Dream-
Matcher [86] based on mutual self-attention outperforms in
preservation of subject details in most cases.

2) For semantic fidelity, our implementation using multi-expert

JOURNAL OF LATEX CLASS FILES, VOL. 14, NO. 8, AUGUST 2015

17

1

2

3

4

5

6

7

Fig. 13: Evaluation in Content-Aware Editing.
inv + F Attn
F F
edit

edit + F Blend,sp

[17], [66], F F

inv + F Attn

edit

[17], [66], F F

1 - 7

represent F F

inv + F N orm

edit

, F T
inv + F Optim

edit

[30] and F F

inv + F Score

edit

[116] respectively.

inv + F Blend,se

edit

[101], F T

inv + F Score

edit

[107],

guidance effectively avoids overfitting in some examples,
maintaining the generative capacity of pre-trained T2I model.

In addityion, we carry out the comprehensive quantitative
experiment on above methods with constructed collection of

JOURNAL OF LATEX CLASS FILES, VOL. 14, NO. 8, AUGUST 2015

18

1

2

3

1

2

3

Fig. 14: Evaluation in Content-Free Editing. 1 - 3 represent
(our implementa-
[86] and F T
, F T
inv + F N orm
F T
edit
tion) respectively.

inv + F Score

inv + F Attn
edit

edit

prompt templates, which encompasses rich and diverse scenarios
for customization. The experiment details and results are presented
in the supplementary materials.

Moreover, we attempt to adapt approaches [17], [101], [109]
in content-aware tasks to customization for investigating their
potential capabilities of zero-shot customization. However, these
methods either fail to achieve significant performance improve-
ment [101] or struggle with maintaining subject identity [17],
[109]. We encourage researchers to explore this unsolved chal-
lenge and improve the performance of existing methods.

7 TRAINING-BASED IMAGE EDITING

Aforementioned works [16], [32], [33], [35] solve editing tasks in
zero-shot or few-shot fashion. Due to the plug-and-play charac-
teristics, these methods are widely studied and applied in many
scenarios. Nevertheless, some of these advanced approaches ne-
cessitate test-time optimization [38], [41], [66], [116] or require
users to adjust pivotal parameters [17], [19], [32], [80], which
impede their applicability. To tackle these challenges, a big family
of studies [119], [182] intend to train a task-specific model with
amount of data, to directly transform the source image to target
one under user guidance. Specifically, they can be regarded as
the extension of tuning-based approaches [38], [41], where source
images are encoded by newly introduced parameters. Several
researchers [83], [88], [98], [113] also combine the pre-trained
editing models [13], [119] with Fedit for better outcome.

Without the aid of large-scale T2I models [13], [14], most
of early works [267], [274], [275], [276] are restricted in terms
of guidance diversity and generalization. Therefore, we mainly
introduce studies building upon pre-trained models. To incorporate
source images into base model, these methods have to design
the proper injection schemes for adapting different tasks. For

existing training-based editing methods [31], [37], [119], [147],
we enumerate several commonly used strategies in following and
categorize them based on editing tasks.

1) Content-Aware Injection Scheme. There are several injec-
tion schemes for content-aware editing tasks, where methods
require to retain low-level semantic contents. 1. Image Con-
catenation. Some works [119], [122] concatenate the noisy
latent with image condition in each denoising stage, while
modifying the weights of input layer to accept additional
channels. 2. Latent Blending. Several approaches [127],
[129], [138] blend source image with generating one in
certain denoising steps. 3. Image Adapter. Another group
of studies [37], [131], [134] introduce auxiliary branched
network to process the source image, while modulating
features in the main branch.

2) Content-Free Injection Scheme. For content-free editing
tasks, methods require to extract high-level semantics from
source images, while overlooking irrelevant contents. Most
of these works introduce additional image adapter to process
image features, and subsequently integrate the processed
features into original model. There are two kinds of adapters
in this group. 1. Textual Space Adapter. Some methods [31],
[143], [148] project image features to textural space, facilitat-
ing the text-driven generation and retaining global semantic.
2. Latent Space Adapter. Other works [147], [182] enable
the communication between features of source image and
generating one through additional modules, which outper-
form in capturing finer details.

We demonstrate these strategies in Fig. 15 and Fig. 16 respec-
tively, which showcase the utilization in several representative
studies [37], [119], [126], [129], [131], [148], [182]. Significantly,
methods are able to exploit different injection schemes in conjunc-
tion to adapt challenging tasks [20], [31], [124], [130]. Moreover,
due to the wide variety of editing scenarios, these methods have
to build task-specific dataset accordingly. We present the injection
scheme and data source of reviewed methods in TABLE 2, and
organize these works based on editing tasks.

7.1 Content-Aware Editing

In this section, we introduce several widely studied scenarios in
content-aware editing tasks.

7.1.1 Instruction-Based Image Editing
Instruction-based editing [119], [120], [127] provides a intuitive
way for human beings to manipulate images, where users input
a command-style text instead of an exhaustive description. Since
original T2I models [13], [14], [191] are trained with static texts,
they exhibit limited capacity in understanding the instruction.
Therefore, it’s necessary for researchers [119], [120], [121] to
collect sufficient training triplets, which contain instruction, source
image, and corresponding edited image. To address the challenge,
InstructPix2Pix [119] first optimizes GPT-3 [277] to infer both
instruction and target description from image caption. This step
enables the method to leverage zero-shot editing technique [32]
to translate the image into edited one based on source and target
descriptions. Through employing concatenation scheme illustrated
in top of Fig. 15, InstructPix2Pix is trained to map source image
to target one under instruction guidance. However, the synthesized
dataset still contains a certain amount of low-quality samples.
In order to tackle the issue, MagicBrush [120] hires technical

JOURNAL OF LATEX CLASS FILES, VOL. 14, NO. 8, AUGUST 2015

19

In addition, SmartEdit [125] considers more challenging scenarios,
where the method requires to comprehend complicated instruc-
tion and carry out further reasoning. Specifically, it proposes a
Bidirectional Interaction Module (BIM) to process image features
extracted from LLaVA’s visual encoder, which encompasses rich
information to infer the precise visual transformation.

7.1.2 Image Inpainting
Inpainting is designed to fill the interesting area with meaningful
contents, where the modification region is identified by a binary
mask. Building upon T2I models, a group of methods [125], [126]
complete the missing part under text guidance. Several pre-trained
models [13], [191] naturally support text-driven inpainting. In
training time, they randomly erase part of image and predict pixels
with global description. However, this training strategy does not
closely align the semantics of masked area and text prompt, mak-
ing it difficult to perform fine-grained and faithful manipulation.
To alleviate the problem, Imagen Editor [126] proposes a sophisti-
cated dataset, named EditBench. It handcrafts mask conditions in
varying coarse-levels as well as corresponding descriptions. Fur-
thermore, SmartBrush [127] employs the precision factor of mask
as additional condition, which reflects the degree of alignment
between the shapes of mask and inpainted object. Meanwhile, the
method simultaneously estimates the mask for preserving pixels
in out-of-mask region. In addition, PowerPaint [128] differentiates
distinct inpainting scenes and learns the task-related embedding to
adapt various scenarios.

Integrating the object from reference image into source image
is also a challenging task, which entails methods coherently
compositing portions from different inputs. To prevent inpainting
in a copy-and-paste manner, Paint-by-Example (PbE) [31] extracts
global semantic of reference image through CLIP encoder [196],
and incorporates into the base model
through cross-attention
layers. ObjectStitch [129] introduces content adapter to process
reference image. Meanwhile, as illustrated in middle of Fig. 15,
it blends the source image and generating one in each denoising
step to maintain the background contents. Moreover, Reference-
Based Image Composition (RIC) [130] further employs sketch
information for structural control inside masked area. Instead
of using CLIP image encoder, PhD [131] adopts a branched
network [37] to process copy-and-paste image. According to the
bottom part of Fig. 15, the network predicts offsets to modulate
features in main branch. AnyDoor [20] employs self-supervised
model [282] to extract expressive features of reference object,
while leveraging auxiliary detail extractor [37] to retain details.

7.1.3 Image Translation
Image translation [283], [284] purposes to transfer the source
image to target domain, like night to daytime, sketch to natural
image, etc. Several studies [37], [133], [134], [136] train with
paired images from source and target domains. To incorporate
image condition into diffusion model, like edge [285], skele-
ton [286], depth [287], and so on, ControlNet [37] and it’s
concurrent work [132] introduces additional branched network
to modulate the features in backbone model through predicted
offsets. Specifically, ControlNet adopts the architecture and pre-
trained parameters from native noise estimator [203] with ad-
ditional zero-initialized convolution layers, which are used to
process source image and adjust the output of branched network.
Similarly, SCEdit [133] introduces lightweight SC-Tuner for ef-
ficient training. Different from these studies, where an unique

Fig. 15: Content-aware editing injection schemes. The illus-
trated methods are [37], [119], [126], [129], [131]. The orange
block indicates operation of each scheme. Copy-and-paste image
in (c) is obtained by filling the segmented foreground object into
the interesting area of background image. The output of image
adapter in (c) is used to modulate the features from backbone.

workers to generate high-quality images through professional
platform [15]. Moreover, the method simultaneously considers
single-turn and multi-turn editing scenarios, where the later needs
workers to iteratively manipulate the edited image from last turn,
offering a more challenging setting. Borrowing the idea from
RLHF (Reinforcement Learning with Human Feedback) [278],
HIVE [121] ranks edited images to build auxiliary reward dataset,
which is used to train an in-domain reward model. The method
then fine-tunes the instruction-based model [119] to maximize
reward expectations for better performance.

In addition, some studies [122], [123] incorporate traditional
vision tasks into instruction-based editing framework. InstructDif-
fusion [122] proposes IEIW (Image Editing in the Wile) dataset to
unify a variety of tasks, such as segmentation [279], [280], [281],
key point detection, and so on. For example, object detection is
drawing a bounding box in proper region. Through constructing
instructions and image pairs with off-the-shelf tools [31], [260],
InstructDiffusion is applicable for versatile purposes. Furthermore,
to avoid confusion in various editing scenes, Emu-Edit [123] intro-
duces task embedding as an additional condition. The embedding
prevents the method executing incorrect action, such as applying
segmentation in object manipulation task.

Moreover, since CLIP is trained with static texts, it’s dif-
ficult
to precisely interpret command-style sentence. Several
methods [124], [125] exploit Multimodal Large language model
(MLLM) to tackle the issue. MGIE employs LLaVA [217] to ex-
tract more expressive features from instruction-image pair, which
are incorporated into base model through injected attention layers.

JOURNAL OF LATEX CLASS FILES, VOL. 14, NO. 8, AUGUST 2015

20

[141], [142] aim for general class customization. Taming [139]
and InstantBooth [140] use CLIP image encoder [196] to extract
identity information, and introduce learnable attention layers to
inject visual condition. Adapter in E4T [141] additionally receives
noisy latent to predict separate embedding in each denoising
step, which is summed with domain-specific word embedding
to preserve domain properties. Meanwhile, the method employs
regularization term to constraint the magnitude of residual embed-
ding to prevent overfitting. Since regularization term may impairs
the identity, ProFusion [142] proposes Fusion Sampling to tackle
the issue, while keeping generative diversity. Similar to score-
based editing methods [52], [107], Fusion Sampling intervenes
the sampling process with multi-noise guidance for both content
consistency and semantic fidelity.

Another group of works [143], [144], [145], [146], [290],
[291], [292] concentrate on human personalization, where identity
maintenance is an essential requirement. To address the concept
mixing issue in multi-identity customization, which confuses
characteristics of different persons, FastComposer [143] blends
the image embedding and corresponding word embedding of each
subject to distinguish different identities. Meanwhile, the method
also introduces attention loss [61] [78] to make each identifier
attend to correct region. In order to mitigate the scarcity of images
belonging to the same person in existing datasets [235] [238], Pho-
toMaker [144] builds a novel human dataset through sophisticated
pipeline, where the image condition is dissimilar with training
target in viewpoints, expressions and so on. The improvement
increases the diversity of customized results. In addition, since
CLIP [196] is insufficient for preserving facial details, Photo-
verse [145] processes image embedding through established image
adapter. Other methods [146] [290] [292] exploit pre-trained face
model for extracting more expressive representation of human
identity. Among them, InstantID [146] further introduces auxil-
iary branched network [37] to incorporate expression information
(facial keypoints) for maintaining finer details.
• Domain-Agnostic Customization. Recently, a number of stud-
ies [147], [148], [149], [150], [151], [153], [182], [293] learn
the customization model upon large dataset [2], [214], [242] for
domain-agnostic customization. Some of these approaches [147],
[148], [149], [151], [182] explore the personalization of single
subject. ELITE [147] employs global and local mapping networks
to encode coarse semantics and object details respectively, where
through attention
the features are integrated into base model
layers. Instead of extracting image features from CLIP [196],
BLIP-Diffusion [148] exploits the multimodal encoder from
BLIP-2 [260], which jointly processes source image and prompt
to extract text-aligned features. Based on E4T [141], Domain-
Agnostic [149] enhances the pipeline for open-domain customiza-
tion. It uses contrastive loss [40] to make image embedding
close to the nearest word embedding, while far from others with
different semantics. Meanwhile, the method introduces additional
hypernetwork to modulate the weights in attention layers [54] for
better retention of details.

Other approaches [150], [152], [153] support multi-subject
customization. UMM [150] introduces Text-and-Image Unified
Encoder (TIUE) to embed text and image into a unified space.
For each subject, TIUE replaces corresponding word embedding
with subject one, while keeping others unchanged to prevent
overfitting issue. Besides, Subject-Diffusion [152] improves the
training strategy by taking advantage of various image informa-
tion. It first processes training data [214] through off-the-shelf

Fig. 16: Content-free editing injection schemes. The illustrated
methods are [148], [182]. The red box in (a) indicates the
insertion of subject embedding into the target embedding. The
image adapter in (b) enables the communication of features from
generating images and source images.

network is learned for different domains, other works [134], [135],
[136] handle multiple modalities in a single network. UniCon-
trol [134] employs Mixture-of-Experts (MOEs) [288] architecture
to aggregate features from distinct conditions, reflecting properties
of each modality in final image. Instead of estimating features
offsets, Cocktail [135] and Uni-ControlNet [136] modulate the
normalized features by adjusting mean and standard deviation.

Above methods require paired data to learn the translation
model. Another line of research [137], [138] inherits the idea of
cycle consistency loss from GAN-based counterpart [284] and
trains with unpaired images. CycleNet [137] introduces cycle
consistency regularization to preserve translation-unrelated con-
tent, while proposed self regularization ensures the alignment
with target distribution. CycleGAN-Turbo [138] employs Latent
Consistency Model (LDM) [289] to accelerate sampling process
and adjusts the injection scheme accordingly, where the noisy
image is directly fed into base model for structure consistency.
In addition to cycle loss, the method exploits adversarial loss [8]
to generate the image belonging to target domain.

7.2 Content-Free Editing

Content-free editing tasks [38], [40], [147], [157] intend to main-
tain the high-level semantic of source images in final result, where
the common injection schemes are demonstrated in Fig. 16. In
following, we introduce the advanced methods in subject-driven
and attribute-driven customization.

7.2.1 Subject-Driven Customization
Subject-driven customization is designed to grasp the identity of
the target, and generate novel images to place it in new context. We
organize related approaches based on their applicable domains.
• Domain-Aware Customization. A family of methods focus on
personalization of subjects in specific domain [139], [140], [141],
[143], like animals [236], or human [235]. Some of works [139],

JOURNAL OF LATEX CLASS FILES, VOL. 14, NO. 8, AUGUST 2015

tools [213], [260], [294] to get multiple labels, like object box,
semantic mask and so on. Through these auxiliary information,
the method localizes each subject in source image and exploits
existing techniques [61], [143], [295] for better supervision, which
achieves good balance between consistency and generative diver-
sity. In addition, Instruct-Imagen [153] further supports multiple
modalities, such as mask, depth and edge maps, along with
instruction guidance for more flexible customization. Specifically,
it reuses the backbone network [14] to extract expressive features
from each image-text pair. The method then incorporates these
features into base model through newly added attention modules,
accomplishing multi-modal customization.

7.2.2 Attribute-Driven Customization
Extracting the disentangled attributes from a holistic concept is
a challenging task. Similar with the approaches in subject-driven
customization, ArtAdapter [154] leverages image encoder [296]
and introduces auxiliary adapter to capture the style from source
images. Recently, another line of research [155], [156], [157]
intends to extract the attributes in a finer approach. For example,
DreamCreature [155] first employs multi-level hierarchical clus-
tering to distinguish each concept based on DINO features [297],
which corresponds to a unique word embedding. Then, it fine-
tunes with entropy-based attention loss for better disentanglement
of different concepts. Work from [156] introduces a set of encoders
to extract multiple attributes from image, like material and color
etc. Furthermore, it leverages BLIP-2 [260] to get text predictions
under attribute-related question, and aligns the concept embedding
with text embedding to alleviate entanglement. Different from
these methods, pOps [157] combines distinct concepts in CLIP
image space, where the assembled embedding is used to condition
DALLE-2 [15] to generate the final result.

8 EXTENSION IN VIDEO EDITING
In this section, we briefly talk about the applications of image edit-
ing techniques in video domain. Since text-to-image models [13],
[14], [181] are trained with static images, simply exploiting
advanced algorithm [17], [32] to edit each frame independently
often causes incoherent results, as evident in Fig. 17. In order to
tackle the temporal inconsistency issue, some works leverage prior
knowledge from pre-trained video diffusion models (VDMs) [26],
[158] or train a video editing model from scratch [160], [161]. In
contrast, due to the scarcity of available data, other works [171],
[298], [299], [300], [301] accommodate 2D algorithms to video in
zero-shot or one-shot manner. In this section, we discuss several
solutions for improvement of temporal coherency.

8.1 Utilization of Motion Prior

Some methods [158], [159] employ pre-trained VDMs for motion
guidance. Dreamix [158] feeds the downscaled noisy video into
cascaded VDM [26] along with text prompt, resulting in the
edited video with temporal consistency. AnyV2V edits the first
frame, and generate the whole video through image-to-video
model [302]. Other works [160], [161] instead train an editing
model from scratch. To avoid training with scarce text-video
pairs, Gen-1 [160] learns the model based on image conditions.
Specifically, the method randomly chooses a middle frame as
content guidance, while utilizing estimated depth maps [287] as
geometry reference to enhance appearance and structure coherence
respectively. During inference, Gen-1 maps the text embedding

21

Fig. 17: Inconsistency caused by frame-by-frame editing. The
example is sourced from [164].

to image features through prior model to further support text
guidance. FlowVid [161] accomplishes editing in an inpainting
fashion. It warps the first frame to propagate pixels along time
dimension through pre-trained optical flow model [303]. The
method then learns to fill the meaningless region in warped video.
During inference, FlowVid only edits the first frame, and refines
warped video to get desired outcome.

8.2 Cross-Frame Attention

As discussed in Section 5, mutual self-attention mechanism builds
correspondence among image features from different sources.
Inspired by the idea, some studies [162], [163], [164], [165]
introduce spatial-temporal attention (ST-Attn) modules to replace
original self-attention modules for cross-frame attention. Specifi-
cally, ST-Attn queries in reference frames for temporal coherency.
However, the simple replacement is insufficient to obtain desired
results. Therefore, a group of works [162], [163], [165] boost the
performance in following approaches.
• One-Shot Tuning. Since images from source video may not
conform to the input distribution of T2I models, simply employing
ST-Attn blocks is insufficient for temporal consistency. To tackle
the issue, several works [162], [163], [164] fine-tune original
parameters to fit the video data in a one-shot manner. Tune-A-
Video (TAV) [162] optimizes ST-Attn modules and additional
temporal self-attention layers (T-Attn) to fit source video. After
tuning, the method refines temporal correspondence across frames.
Following works [163], [164] inherit the idea from TAV, while
further optimizing “null-text” embedding like in NTI [66] to
correct reconstruction error under high guidance scale [186].
• Local Editing. Ordinary ST-Attn module changes the content
in unrelated region. To address the problem, some works [163],
[164], [165] inherit 2D techniques [17], [32], [71] to retain
irrelevant pixels in source video. Borrowing the idea from [32],
Edit-A-Video (EAV) [163] infers the binary mask for preserving
background content. Furthermore, it proposes Temporal Consis-
tent Blending (TC Blending) to enhance temporal smoothness,
which fuses masks estimated in first and former frames through
cross-frame attention map. Moreover, Video-P2P [164] and it’s
concurrent work [304] further apply attention injection scheme in
P2P [32] for finer modification. In addition, FateZero [165] merges
cross-frame attention maps from source and generating videos for
both structure and appearance consistencies.

JOURNAL OF LATEX CLASS FILES, VOL. 14, NO. 8, AUGUST 2015

8.3 Propagation of Image Information

Another technique family [27], [166], [168], [169], [171], [173],
[305] edits several key frames and propagate the pixel / feature
information to other frames based on the inter-frame correspon-
dence, which is identified through off-the-shelf tools [27], [166],
[305], or feature properties [171], [172]. We organize these studies
based on their propagation spaces.
• Propagation in Image Space. A group of studies [166],
[169], [305] track pixels through pre-trained models [306], [307]
and propagate edited pixels from key frames to the whole
video, achieving temporal consistency. One of promising re-
search lines [166], [167], [168] is tracking associated pixels
in canonical space through Neural Layered Atlas (NLA) [307].
Specifically, NLA is trained on video dataset to estimate 2D
atlases for each object and background, which serve as canonical
representations throughout the video. It correlates pixel located
at (x, y, t) and corresponding pixel at (u, v) in layered atlases
through learned mapping networks. Here, (x, y, t) and (u, v)
are coordinates in video and atlas spaces respectively. Based
on NLA, Text2LIVE [166] first pre-trains a editing model for
specific target with semantic and structure losses [196], [251]. It
then edits atlas images through pre-trained model and propagates
pixels to each frame based on mapping relationship. Furthermore,
VidEdit [167] adopts a more subtle approach. Instead of editing
the whole image, it crops the object in foreground atlas using pre-
trained segmentation model [308], [309] and edits the small patch
with auxiliary structure guidance [37], [285]. Through replacing
the edited patch in it’s original location and performing propa-
gation, the method obtains more consistent outcome. Different
from these works, StableVideo [168] edits the video frame by
frame to leverage various viewpoint information from previous
frames. Specifically, the method propagates pixels in previous
edited image to current frame through forward and backward
mapping operations. To complete the region which is missing
in previous frames, StableVideo refines the image following 2D
technique [180], which inverts the image back to noise space and
improves the quality through backward process.

Fixed mapping relationship [307] hinders shape-aware editing,
like modifying the contour of foreground object. To alleviate the
issue, Shape-aware NLA [169] first performs shape modification
on the key frame, which is fed to semantic correspondence
model [310] to identify the deformation of each pixel. Through
deformation field and original mapping network,
the method
corrects the mapping between video and atlas spaces, achiev-
ing more consistent result under shape variation. From another
perspective, DiffusionAtlas [170] trains additional network with
several objectives [22], [169] to refine the mapping relationship.
• Propagation in Feature Space. The sampling process in dif-
fusion model allows methods to rectify undesired content step by
step. Therefore, some methods [27], [171], [172], [173] propagate
diffusion features in each denoising step. TokenFlow [171] cap-
tures motion dynamic through calculating the similarity of features
from self-attention modules. It first edits key frames simultane-
ously based on cross-frame attention, and then propagates their
image tokens through established inter-frame correspondence.
Specifically, for each patch in intermediate images, the method
fuses associated tokens in neighbour key frames, where the blend-
ing factor depends on temporal distance. In addition, Fairy [172]
argues that the cross-frame attention implicitly tracks relevant
features. Therefore, it chooses several reference images from video

22

and edits the video through anchor-based cross-frame attention,
where key and value are sourced from reference frames. Inspired
from Token Merging (ToMe) [311], VidToMe [173] uses bipartite
soft matching algorithm to construct inter-frame correspondence,
and propagates image tokens across frames through merging and
unmerging operations. From another perspective, FLATTEN [27]
employs pre-trained optical flow model [312] to build motion
trajectory for each pixel. Therefore, image tokens only attend to
relevant ones in the same path for cross-frame attention, mitigating
the negative effect from uncorrelated patches.

9 FUTURE DIRECTION
Recent studies [17], [20], [32], [54], [182] have made tremendous
progress in multimodal-guided image editing. However, due to the
diversity and complexity of editing tasks, undesired results still
persist in these methods. In this section, we talk about several
unresolved issues and challenges in existing methods, suggesting
possible future directions for researchers.
• Challenges in Content-Aware Editing. For content-aware
editing tasks, existing methods [17], [32], [92], [110] are unable
to handle with multiple editing scenarios and control signals.
This limitation forces applications to switch the proper back-end
algorithm for different tasks. Moreover, some advanced methods
are unfriendly in terms of ease of use. Several approaches [19],
[32], [80] require users adjusting pivotal parameters to get optimal
results, while others need cumbersome inputs, like source and
target prompts [66], [71], or auxiliary masks [35], [110].
• Challenges in Content-Free Editing. For content-free editing
tasks, existing methods [38], [40], [54] struggle with lengthy
test-time tuning process [41], [46] and overfitting issues [38],
[257]. Several works aim to alleviate the problem through opti-
mizing small number of parameters [41], [54], [204] or training
a customization model from scratch [147], [291]. However, they
often loss finer details of personalized subject or exhibit inferior
generalization ability. Besides, current methods also fall short
in extracting abstract concepts from few images. Concept De-
composition [48] learns multi-level attributes of the subject, but
requires cumbersome tuning process. Other approaches introduce
contrastive loss [40], [50] or identify concept-related channels [49]
to steer the gradient descent. However, they can not completely
decouple the desired concept from other visual elements.
• Challenges in Training-Based Image Editing. For specific
editing scenarios, some training-based methods [31], [37], [119],
[122] generate available training data automatically with the aid
of off-the-shelf tools [32], [213], [260] to alleviate laborious hand-
crafted collection. Nevertheless, low-quality and incorrect samples
still persist in synthetic dataset, which impair the model perfor-
mance. In addition to the complex construction process of training
data, since methods require to modify the original architecture for
accommodating task-specific properties, it’s difficult for building
a versatile model to achieve multiple editing goals.
• Challenges in Video & 3D Editing. Image editing techniques
provide valuable solutions for video [159], [165], [166], [171] and
3D [23], [24] arenas. However, due to the scarcity of available
high-quality dataset in these realms, temporal or multi-view in-
consistency still exists in existing works.

10 CONCLUSION
In this work, we survey over three hundred papers in field of
multimodal-guided image editing based on text-to-image diffusion

JOURNAL OF LATEX CLASS FILES, VOL. 14, NO. 8, AUGUST 2015

models. First, we define the scope of editing from a more gen-
eralized perspective, including numerous uninvolved methods in
previous literature. We then provide an exhaustive categorization
of user guidance and editing scenarios. Subsequently, the proposed
unified framework integrates existing state-of-the-art methods,
which consists of two algorithm families. This framework allows
users to select optimal inversion and editing algorithms according
to different purposes. In addition, we extend our discussion to
video editing, introducing several major solutions for temporal
inconsistency. Finally, we present open challenges in the field and
suggest potential future research directions. Our work provides
a comprehensive analysis of current approaches, and investigates
the essence and inherent logic of editing methods from a novel
perspective, filling a critical gap in the research area.

REFERENCES
[1]

C. Schuhmann, R. Beaumont, R. Vencu, C. Gordon, R. Wight-
man, M. Cherti, T. Coombes, A. Katta, C. Mullis, M. Wortsman,
P. Schramowski, S. Kundurthy, K. Crowson, L. Schmidt, R. Kaczmar-
czyk, and J. Jitsev, “LAION-5B: an open large-scale dataset for training
next generation image-text models,” in NeurIPS, 2022. 1, 6
C. Schuhmann, R. Vencu, R. Beaumont, R. Kaczmarczyk, C. Mullis,
A. Katta, T. Coombes, J. Jitsev, and A. Komatsuzaki, “LAION-400M:
open dataset of clip-filtered 400 million image-text pairs,” ArXiv, 2021.
1, 6, 20
K. Desai, G. Kaul, Z. Aysola, and J. Johnson, “Redcaps: Web-curated
image-text data created by the people, for the people,” in NeurIPS, 2021.
1
K. Srinivasan, K. Raman, J. Chen, M. Bendersky, and M. Najork,
“Wit: Wikipedia-based image text dataset for multimodal multilingual
machine learning,” in SIGIR, 2021, pp. 2443–2449. 1
P. Sharma, N. Ding, S. Goodman, and R. Soricut, “Conceptual captions:
A cleaned, hypernymed, image alt-text dataset for automatic image
captioning,” in ACL, 2018. 1, 6
H. Ding, C. Liu, S. He, X. Jiang, and C. C. Loy, “MeViS: A large-scale
benchmark for video segmentation with motion expressions,” in ICCV,
2023. 1
B. Thomee, D. A. Shamma, G. Friedland, B. Elizalde, K. Ni, D. Poland,
D. Borth, and L. Li, “YFCC100M: the new data in multimedia re-
search,” ACM, 2016. 1
I. J. Goodfellow, J. Pouget-Abadie, M. Mirza, B. Xu, D. Warde-Farley,
S. Ozair, A. C. Courville, and Y. Bengio, “Generative adversarial nets,”
in NeurIPS, 2014. 1, 20
D. P. Kingma and M. Welling, “Auto-encoding variational bayes,” in
ICLR, 2014. 1, 3, 4

[2]

[3]

[4]

[5]

[6]

[7]

[8]

[9]

[10] L. Dinh, D. Krueger, and Y. Bengio, “NICE: non-linear independent
components estimation,” in ICLR, Y. Bengio and Y. LeCun, Eds., 2015.
1

[11] G. Y. Park, J. Kim, B. Kim, S. W. Lee, and J. C. Ye, “Energy-based
cross attention for bayesian context update in text-to-image diffusion
models,” NeurIPS, 2024. 1, 3, 6, 14
J. Ho, A. Jain, and P. Abbeel, “Denoising diffusion probabilistic
models,” in NeurIPS, 2020. 1, 3, 4, 10, 11

[12]

[13] R. Rombach, A. Blattmann, D. Lorenz, P. Esser, and B. Ommer, “High-
resolution image synthesis with latent diffusion models,” in CVPR,
2022. 1, 2, 3, 4, 8, 9, 11, 15, 16, 18, 19, 21

[14] C. Saharia, W. Chan, S. Saxena, L. Li, J. Whang, E. L. Denton, S. K. S.
Ghasemipour, R. G. Lopes, B. K. Ayan, T. Salimans, J. Ho, D. J. Fleet,
and M. Norouzi, “Photorealistic text-to-image diffusion models with
deep language understanding,” in NeurIPS, 2022. 1, 2, 4, 5, 8, 11, 18,
21

[15] A. Ramesh, P. Dhariwal, A. Nichol, C. Chu, and M. Chen, “Hierarchical
text-conditional image generation with clip latents,” ArXiv, 2022. 1, 4,
19, 21

[16] N. Tumanyan, M. Geyer, S. Bagon, and T. Dekel, “Plug-and-play
diffusion features for text-driven image-to-image translation,” in CVPR,
2023. 1, 3, 5, 6, 8, 11, 12, 15, 18

[17] M. Cao, X. Wang, Z. Qi, Y. Shan, X. Qie, and Y. Zheng, “MasaCtrl:
Tuning-free mutual self-attention control for consistent image synthesis
and editing,” in ICCV, 2023. 1, 3, 5, 6, 8, 11, 12, 13, 15, 16, 17, 18, 21,
22

[18] G. Parmar, K. K. Singh, R. Zhang, Y. Li, J. Lu, and J. Zhu, “Zero-shot

image-to-image translation,” in SIGGRAPH, 2023. 1, 3, 6, 11

23

[19] B. Kawar, S. Zada, O. Lang, O. Tov, H. Chang, T. Dekel, I. Mosseri, and
M. Irani, “Imagic: Text-based real image editing with diffusion models,”
in CVPR, 2023. 1, 3, 4, 6, 8, 9, 11, 12, 13, 15, 16, 18, 22

[20] X. Chen, L. Huang, Y. Liu, Y. Shen, D. Zhao, and H. Zhao, “AnyDoor:
Zero-shot object-level image customization,” CVPR, 2024. 1, 2, 3, 6,
18, 19, 22

[21] C. Liu, X. Li, and H. Ding, “Referring image editing: Object-level

image editing via referring expressions,” in CVPR, 2024. 1, 6

[22] B. Poole, A. Jain, J. T. Barron, and B. Mildenhall, “Dreamfusion: Text-

to-3d using 2d diffusion,” in ICLR, 2023. 1, 4, 14, 15, 22

[23] Y. Chen, Z. Chen, C. Zhang, F. Wang, X. Yang, Y. Wang, Z. Cai,
L. Yang, H. Liu, and G. Lin, “Gaussianeditor: Swift and controllable
3d editing with gaussian splatting,” CVPR, 2024. 1, 22

[25]

[24] A. Haque, M. Tancik, A. A. Efros, A. Holynski, and A. Kanazawa,
“Instruct-nerf2nerf: Editing 3d scenes with instructions,” in ICCV, 2023.
1, 3, 22
J. Ho, T. Salimans, A. A. Gritsenko, W. Chan, M. Norouzi, and D. J.
Fleet, “Video diffusion models,” in NeurIPS, 2022. 1, 4
J. Ho, W. Chan, C. Saharia, J. Whang, R. Gao, A. A. Gritsenko, D. P.
Kingma, B. Poole, M. Norouzi, D. J. Fleet, and T. Salimans, “Imagen
video: High definition video generation with diffusion models,” Arxiv,
2022. 1, 21

[26]

[27] Y. Cong, M. Xu, C. Simon, S. Chen, J. Ren, Y. Xie, J. P´erez-R´ua,
B. Rosenhahn, T. Xiang, and S. He, “FLATTEN: optical flow-guided
attention for consistent text-to-video editing,” ICLR, 2024. 1, 3, 22

[28] G. Liu, M. Xia, Y. Zhang, H. Chen, J. Xing, X. Wang, Y. Yang, and
Y. Shan, “StyleCrafter: Enhancing stylized text-to-video generation with
style adapter,” Arxiv, 2023. 1

[29] S. Xu, Y. Huang, J. Pan, Z. Ma, and J. Chai, “Inversion-free image

editing with natural language,” CVPR, 2024. 2, 6, 10

[30] M. Brack, F. Friedrich, K. Kornmeier, L. Tsaban, P. Schramowski,
K. Kersting, and A. Passos, “LEDITS++: limitless image editing using
text-to-image models,” CVPR, 2024. 2, 3, 6, 8, 11, 13, 15, 16, 17
[31] B. Yang, S. Gu, B. Zhang, T. Zhang, X. Chen, X. Sun, D. Chen,
and F. Wen, “Paint by Example: Exemplar-based image editing with
diffusion models,” in CVPR, 2023. 2, 3, 5, 6, 18, 19, 22

[32] A. Hertz, R. Mokady, J. Tenenbaum, K. Aberman, Y. Pritch, and
D. Cohen-Or, “Prompt-to-prompt image editing with cross-attention
control,” in ICLR, 2023. 1, 2, 3, 4, 5, 6, 8, 10, 11, 12, 13, 15, 16,
18, 21, 22

[33] Y. Alaluf, D. Garibi, O. Patashnik, H. Averbuch-Elor, and D. Cohen-Or,
“Cross-image attention for zero-shot appearance transfer,” SIGGRAPH,
2024. 2, 3, 5, 6, 11, 12, 15, 18

[34] Y. Jia, Y. Yuan, A. Cheng, C. Wang, J. Li, H. Jia, and S. Zhang,
“DesignEdit: Multi-layered latent decomposition and fusion for unified
& accurate image editing,” Arxiv, 2024. 2, 3, 5, 6, 12, 13

[35] Y. Shi, C. Xue, J. Pan, W. Zhang, V. Y. F. Tan, and S. Bai, “DragDif-
fusion: Harnessing diffusion models for interactive point-based image
editing,” ICLR, 2024. 2, 3, 4, 5, 6, 8, 9, 14, 15, 16, 18, 22

[36] Y. Zhang, N. Huang, F. Tang, H. Huang, C. Ma, W. Dong, and C. Xu,
“Inversion-based style transfer with diffusion models,” in CVPR, 2023.
2, 3, 6, 8, 10

[37] L. Zhang, A. Rao, and M. Agrawala, “Adding conditional control to
text-to-image diffusion models,” in ICCV, 2023. 1, 2, 3, 5, 6, 18, 19,
20, 22

[38] N. Ruiz, Y. Li, V. Jampani, Y. Pritch, M. Rubinstein, and K. Aberman,
“Dreambooth: Fine tuning text-to-image diffusion models for subject-
driven generation,” in CVPR, 2023. 1, 2, 3, 5, 6, 8, 9, 13, 15, 16, 18,
20, 22

[39] A. Agarwal, S. Karanam, T. Shukla, and B. V. Srinivasan, “An image is
worth multiple words: Multi-attribute inversion for constrained text-to-
image synthesis,” Arxiv, 2023. 2, 3, 6, 9

[40] Z. Huang, T. Wu, Y. Jiang, K. C. K. Chan, and Z. Liu, “ReVersion:
Diffusion-based relation inversion from images,” Arxiv, 2023. 2, 3, 6,
8, 9, 11, 20, 22

[41] R. Gal, Y. Alaluf, Y. Atzmon, O. Patashnik, A. H. Bermano, G. Chechik,
and D. Cohen-Or, “An image is worth one word: Personalizing text-to-
image generation using textual inversion,” in ICLR, 2023. 1, 3, 5, 6, 8,
9, 11, 18, 22

[42] Z. Dong, P. Wei, and L. Lin, “DreamArtist: Towards controllable one-
shot text-to-image generation via contrastive prompt-tuning,” Arxiv,
2022. 3, 6, 8

[43] D. Valevski, M. Kalman, E. Molad, E. Segalis, Y. Matias, and
Y. Leviathan, “UniTune: Text-driven image editing by fine tuning a
diffusion model on a single image,” TOG, 2023. 3, 6, 8, 11

JOURNAL OF LATEX CLASS FILES, VOL. 14, NO. 8, AUGUST 2015

24

[44]

I. Han, S. Yang, T. Kwon, and J. C. Ye, “Highly personalized text
embedding for image manipulation by stable diffusion,” Arxiv, 2023. 3,
6, 8, 11

[70] D. Miyake, A. Iohara, Y. Saito, and T. Tanaka, “Negative-prompt
Inversion: Fast image inversion for editing with text-guided diffusion
models,” Arxiv, 2023. 3, 6, 10, 12

[45] A. Voynov, Q. Chu, D. Cohen-Or, and K. Aberman, “P+: extended
textual conditioning in text-to-image generation,” Arxiv, 2023. 3, 6, 8,
9

[46] Y. Alaluf, E. Richardson, G. Metzer, and D. Cohen-Or, “A neural space-
time representation for text-to-image personalization,” TOG, 2023. 3,
5, 6, 8, 9, 22

[47] Y. Zhang, W. Dong, F. Tang, N. Huang, H. Huang, C. Ma, T. Lee,
O. Deussen, and C. Xu, “ProSpect: Expanded conditioning for the
personalization of attribute-aware image generation,” Arxiv, 2023. 3,
6, 8, 9, 13

[48] Y. Vinker, A. Voynov, D. Cohen-Or, and A. Shamir, “Concept decom-
position for visual exploration and inspiration,” TOG, 2023. 3, 5, 6, 8,
9, 22

[49] S. Huang, B. Gong, Y. Feng, X. Chen, Y. Fu, Y. Liu, and D. Wang,
“Learning disentangled identifiers for action-customized text-to-image
generation,” Arxiv, 2023. 3, 6, 9, 22

[50] S. Motamed, D. P. Paudel, and L. V. Gool, “Lego: Learning to disen-
tangle and invert concepts beyond object appearance in text-to-image
diffusion models,” Arxiv, 2023. 3, 5, 6, 8, 9, 11, 22

[51] X. He, Z. Cao, N. Kolkin, L. Yu, H. Rhodin, and R. Kalarot, “A data
perspective on enhanced identity preservation for diffusion personaliza-
tion,” ICLR, 2024. 3, 6, 9

[52] K. Lee, S. Kwak, K. Sohn, and J. Shin, “Direct consistency optimization
for compositional text-to-image personalization,” Arxiv, 2024. 3, 6, 8,
9, 13, 16, 20

[53] P. Qiao, L. Shang, C. Liu, B. Sun, X. Ji, and J. Chen, “FaceChain-
SuDe: Building derived class to inherit category attributes for one-shot
subject-driven generation,” CVPR, 2024. 3, 6, 9

[54] N. Kumari, B. Zhang, R. Zhang, E. Shechtman, and J. Zhu, “Multi-
concept customization of text-to-image diffusion,” in CVPR, 2023. 1,
3, 5, 6, 9, 12, 15, 16, 20, 22

[55] Z. Liu, Y. Zhang, Y. Shen, K. Zheng, K. Zhu, R. Feng, Y. Liu, D. Zhao,
J. Zhou, and Y. Cao, “Cones 2: Customizable image synthesis with
multiple subjects,” Arxiv, 2023. 3, 6, 8

[56] Z. Liu, R. Feng, K. Zhu, Y. Zhang, K. Zheng, Y. Liu, D. Zhao,
J. Zhou, and Y. Cao, “Cones: Concept neurons in diffusion models
for customized generation,” in ICML, 2023. 3, 6, 9

[57] L. Han, Y. Li, H. Zhang, P. Milanfar, D. N. Metaxas, and F. Yang,
“SVDiff: Compact parameter space for diffusion fine-tuning,” in ICCV,
2023. 3, 5, 6, 9

[58] E. J. Hu, Y. Shen, P. Wallis, Z. Allen-Zhu, Y. Li, S. Wang, L. Wang,
and W. Chen, “Lora: Low-rank adaptation of large language models,”
in ICLR, 2022. 3, 9

[59] C. Xiang, F. Bao, C. Li, H. Su, and J. Zhu, “A closer look at parameter-

efficient tuning in diffusion models,” Arxiv, 2023. 3, 6, 9

[60] R. Zhao, M. Zhu, S. Dong, N. Wang, and X. Gao, “CatVersion: Concate-
nating embeddings for diffusion-based text-to-image personalization,”
Arxiv, 2023. 3, 6, 8

[61] O. Avrahami, K. Aberman, O. Fried, D. Cohen-Or, and D. Lischinski,
“Break-a-scene: Extracting multiple concepts from a single image,” in
SIGGRAPH, 2023. 1, 3, 6, 9, 15, 20, 21

[62] M. Safaee, A. Mikaeili, O. Patashnik, D. Cohen-Or, and A. Mahdavi-
Amiri, “CLiC: Concept learning in context,” Arxiv, 2023. 3, 6, 9
[63] H. Chen, Y. Zhang, X. Wang, X. Duan, Y. Zhou, and W. Zhu, “Disen-
booth: Disentangled parameter-efficient tuning for subject-driven text-
to-image generation,” Arxiv, 2023. 3, 6, 10

[64] Y. Cai, Y. Wei, Z. Ji, J. Bai, H. Han, and W. Zuo, “Decoupled textual
embeddings for customized image generation,” in AAAI, 2024. 3, 6, 10
[65] S. Hao, K. Han, S. Zhao, and K. K. Wong, “ViCo: Detail-preserving vi-
sual condition for personalized text-to-image generation,” Arxiv, 2023.
3, 6, 8, 10, 15

[66] R. Mokady, A. Hertz, K. Aberman, Y. Pritch, and D. Cohen-Or, “Null-
text inversion for editing real images using guided diffusion models,” in
CVPR, 2023. 1, 3, 5, 6, 8, 10, 11, 12, 13, 15, 16, 17, 18, 21, 22
[67] W. Dong, S. Xue, X. Duan, and S. Han, “Prompt tuning inversion for
text-driven image editing using diffusion models,” in ICCV, 2023. 3, 6,
8, 10, 13

[68] S. Li, J. van de Weijer, T. Hu, F. S. Khan, Q. Hou, Y. Wang, and
J. Yang, “StyleDiffusion: Prompt-embedding inversion for text-based
editing,” Arxiv, 2023. 3, 6, 10, 11
J. Huang, Y. Liu, J. Qin, and S. Chen, “KV inversion: KV embeddings
learning for text-conditioned real image action editing,” in PRCV, 2023.
3, 5, 6, 10

[69]

[71] L. Han, S. Wen, Q. Chen, Z. Zhang, K. Song, M. Ren, R. Gao,
A. Stathopoulos, X. He, Y. Chen, D. Liu, Q. Zhangli, J. Jiang, Z. Xia,
A. Srivastava, and D. Metaxas, “ProxEdit: Improving tuning-free real
image editing with proximal guidance,” in WACV, 2024. 3, 6, 10, 13,
15, 21, 22

[72] B. Meiri, D. Samuel, N. Darshan, G. Chechik, S. Avidan, and R. Ben-
Ari, “Fixed-point inversion for text-to-image diffusion models,” Arxiv,
2023. 3, 6, 10

[73] Z. Pan, R. Gherardi, X. Xie, and S. Huang, “Effective real image editing
with accelerated iterative diffusion inversion,” in ICCV, 2023. 3, 6, 10
[74] B. Wallace, A. Gokul, and N. Naik, “EDICT: exact diffusion inversion

via coupled transformations,” in CVPR, 2023. 3, 6, 10, 11

[75] G. Zhang, J. P. Lewis, and W. B. Kleijn, “Exact diffusion inversion via
bi-directional integration approximation,” Arxiv, 2023. 3, 6, 10, 11
[76] X. Ju, A. Zeng, Y. Bian, S. Liu, and Q. Xu, “PnP Inversion: Boosting
diffusion-based editing with 3 lines of code,” ICLR, 2024. 3, 6, 11, 16
[77] Y. Lin, S. Zhang, X. Yang, X. Wang, and Y. Shi, “Regeneration learning
of diffusion models with rich prompts for zero-shot image translation,”
Arxiv, 2023. 3, 11

[78] K. Wang, F. Yang, S. Yang, M. A. Butt, and J. van de Weijer, “Dynamic
learning: Addressing cross-attention leakage for text-based

prompt
image editing,” in NeurIPS, 2023. 3, 6, 11, 15, 20

[80]

[79] C. H. Wu and F. D. la Torre, “Unifying diffusion models’ latent space,
with applications to cyclediffusion and guidance,” ICCV, 2023. 3, 6, 11
I. Huberman-Spiegelglas, V. Kulikov, and T. Michaeli, “An edit friendly
DDPM noise space: Inversion and manipulations,” CVPR, 2024. 3, 5,
6, 8, 10, 11, 18, 22
J. Choi, Y. Choi, Y. Kim, J. Kim, and S. Yoon, “Custom-Edit: Text-
guided image editing with customized diffusion models,” CVPR, 2023.
3, 5, 6, 8, 11, 12, 15

[81]

[82] O. Patashnik, D. Garibi, I. Azuri, H. Averbuch-Elor, and D. Cohen-Or,
“Localizing object-level shape variations with text-to-image diffusion
models,” in ICCV, 2023. 3, 5, 6, 12, 13

[83] Q. Guo and T. Lin, “Focus on your instruction: Fine-grained and multi-
instruction image editing by attention modulation,” CVPR, 2024. 3, 6,
12, 18

[85]

[84] B. Liu, C. Wang, T. Cao, K. Jia, and J. Huang, “Towards understand-
ing cross and self-attention in stable diffusion for text-guided image
editing,” CVPR, 2024. 3, 6, 12
J. Gu, Y. Wang, N. Zhao, T. Fu, W. Xiong, Q. Liu, Z. Zhang, H. Zhang,
J. Zhang, H. Jung, and X. E. Wang, “PHOTOSWAP: Personalized
subject swapping in images,” in NeurIPS, 2023. 3, 6, 8, 12, 15
J. Nam, H. Kim, D. Lee, S. Jin, S. Kim, and S. Chang, “DreamMatcher:
Appearance matching self-attention for semantically-consistent text-to-
image personalization,” CVPR, 2024. 3, 6, 8, 10, 12, 13, 15, 16, 18

[86]

[87] S. Lu, Y. Liu, and A. W. Kong, “TF-ICON: diffusion-based training-free
cross-domain image composition,” in ICCV, 2023. 3, 6, 12, 13
[88] H. Manukyan, A. Sargsyan, B. Atanyan, Z. Wang, S. Navasardyan, and
H. Shi, “HD-Painter: High-resolution and prompt-faithful text-guided
image inpainting with diffusion models,” Arxiv, 2023. 3, 6, 8, 12, 14,
18

[90]

[89] X. Duan, S. Cui, G. Kang, B. Zhang, Z. Fei, M. Fan, and J. Huang,
“Tuning-free inversion-enhanced control for consistent image editing,”
AAAI, 2023. 3, 6, 12, 15
J. Chung, S. Hyun, and J. Heo, “Style injection in diffusion: A
training-free approach for adapting large-scale diffusion models for
style transfer,” CVPR, 2024. 3, 6, 8, 12

[91] Y. Deng, X. He, F. Tang, and W. Dong, “Z*: Zero-shot style transfer

via attention rearrangement,” Arxiv, 2023. 3, 6, 12, 15

[92] O. Avrahami, O. Fried, and D. Lischinski, “Blended latent diffusion,”

[93]

TOG, 2023. 3, 5, 6, 8, 12, 15, 16, 22
J. Ackermann and M. Li, “High-resolution image editing via multi-stage
blended diffusion,” Arxiv, 2022. 3, 5, 6, 12, 16

[94] E. Levin and O. Fried, “Differential Diffusion: Giving each pixel its

strength,” Arxiv, 2023. 3, 6, 13

[95] Z. Yang, D. Gui, W. Wang, H. Chen, B. Zhuang, and C. Shen, “Object-
aware inversion and reassembly for image editing,” ICLR, 2024. 3, 6,
12, 13

[96] G. Couairon, J. Verbeek, H. Schwenk, and M. Cord, “Diffedit:
Diffusion-based semantic image editing with mask guidance,” in ICLR,
2023. 3, 6, 8, 12, 13

[97] A. Mirzaei, T. Aumentado-Armstrong, M. A. Brubaker, J. Kelly,
A. Levinshtein, K. G. Derpanis, and I. Gilitschenski, “Watch your steps:
Local image and scene editing by text instructions,” Arxiv, 2023. 3, 13

JOURNAL OF LATEX CLASS FILES, VOL. 14, NO. 8, AUGUST 2015

[98] S. Li, B. Zeng, Y. Feng, S. Gao, X. Liu, J. Liu, L. Lin, X. Tang,
Y. Hu, J. Liu, and B. Zhang, “ZONE: zero-shot instruction-guided local
editing,” CVPR, 2024. 3, 6, 12, 13, 18

[99] W. Huang, S. Tu, and L. Xu, “PFB-Diff: Progressive feature blending

diffusion for text-driven image editing,” Arxiv, 2023. 3, 6, 8, 12, 13

[100] P. Li, Q. Nie, Y. Chen, X. Jiang, K. Wu, Y. Lin, Y. Liu, J. Peng, C. Wang,
and F. Zheng, “Tuning-free image customization with image and text
guidance,” CVPR, 2024. 3, 6, 12, 13

[101] S. Zhang, S. Xiao, and W. Huang, “Forgedit: Text guided image editing
via learning and forgetting,” Arxiv, 2023. 3, 6, 8, 9, 12, 13, 15, 16, 17,
18

[102] Q. Wu, Y. Liu, H. Zhao, A. Kale, T. Bui, T. Yu, Z. Lin, Y. Zhang, and
S. Chang, “Uncovering the disentanglement capability in text-to-image
diffusion models,” in CVPR, 2023. 3, 6, 8, 13, 14

[103] X. Song, J. Cui, H. Zhang, J. Chen, R. Hong, and Y. Jiang, “Doubly
abductive counterfactual inference for text-based image editing,” CVPR,
2024. 3, 6, 8, 12, 13

[104] M. Brack, F. Friedrich, D. Hintersdorf, L. Struppek, P. Schramowski,
and K. Kersting, “SEGA: instructing diffusion using semantic dimen-
sions,” NeurIPS, 2023. 3, 6, 8, 13, 14, 16

[105] L. Tsaban and A. Passos, “LEDITS: real image editing with DDPM
inversion and semantic guidance,” Arxiv, 2023. 3, 6, 11, 13, 16
[106] M. Brack, P. Schramowski, F. Friedrich, D. Hintersdorf, and K. Ker-
sting, “The stable artist: Steering semantics in diffusion latent space,”
Arxiv, 2022. 3, 6, 13

[107] Z. Zhang, L. Han, A. Ghosh, D. N. Metaxas, and J. Ren, “SINE: single
image editing with text-to-image diffusion models,” in CVPR, 2023. 3,
6, 8, 13, 14, 15, 16, 17, 20

[108] H. Cho, J. Lee, S. B. Kim, T. Oh, and Y. Jeong, “Noise Map Guidance:
Inversion with spatial context for real image editing,” ICLR, 2024. 3, 6,
10, 14

[109] D. Epstein, A. Jabri, B. Poole, A. A. Efros, and A. Holynski, “Diffusion
self-guidance for controllable image generation,” in NeurIPS, 2023. 3,
5, 6, 8, 14, 16, 18

[110] C. Mou, X. Wang, J. Song, Y. Shan, and J. Zhang, “DragonDiffusion:
Enabling drag-style manipulation on diffusion models,” ICLR, 2024. 3,
5, 6, 8, 11, 13, 14, 15, 16, 22

[111] S. Yang, L. Zhang, L. Ma, Y. Liu, J. Fu, and Y. He, “Magicremover:
Tuning-free text-guided image inpainting with diffusion models,” ICLR,
2024. 3, 6, 14

[112] S. Mo, F. Mu, K. H. Lin, Y. Liu, B. Guan, Y. Li, and B. Zhou, “FreeCon-
trol: Training-free spatial control of any text-to-image diffusion model
with any condition,” CVPR, 2024. 3, 6, 14

[113] C. Mou, X. Wang, J. Song, Y. Shan, and J. Zhang, “DiffEditor: Boosting
accuracy and flexibility on diffusion-based image editing,” ICLR, 2024.
3, 6, 14, 18

[114] N. Huang, F. Tang, W. Dong, T. Lee, and C. Xu, “Region-aware
diffusion for zero-shot text-driven image editing,” Arxiv, 2023. 3, 6,
8, 14, 16

25

[125] Y. Huang, L. Xie, X. Wang, Z. Yuan, X. Cun, Y. Ge, J. Zhou, C. Dong,
R. Huang, R. Zhang, and Y. Shan, “SmartEdit: Exploring complex
instruction-based image editing with multimodal large language mod-
els,” CVPR, 2024. 3, 6, 19

[126] S. Wang, C. Saharia, C. Montgomery, J. Pont-Tuset, S. Noy, S. Pel-
legrini, Y. Onoe, S. Laszlo, D. J. Fleet, R. Soricut, J. Baldridge,
M. Norouzi, P. Anderson, and W. Chan, “Imagen editor and editbench:
Advancing and evaluating text-guided image inpainting,” in CVPR,
2023. 3, 6, 18, 19

[127] S. Xie, Z. Zhang, Z. Lin, T. Hinz, and K. Zhang, “SmartBrush: Text and
shape guided object inpainting with diffusion model,” in CVPR, 2023.
3, 5, 6, 18, 19

[128] J. Zhuang, Y. Zeng, W. Liu, C. Yuan, and K. Chen, “A task is worth
one word: Learning with task prompts for high-quality versatile image
inpainting,” Arxiv, 2023. 3, 6, 19

[129] Y. Song, Z. Zhang, Z. L. Lin, S. Cohen, B. Price, J. Zhang, S. Y. Kim,
and D. G. Aliaga, “ObjectStitch: Object compositing with diffusion
model,” in CVPR, 2023. 3, 6, 18, 19

[130] K. Kim, S. Park, J. Lee, and J. Choo, “Reference-based image compo-
sition with sketch via structure-aware diffusion model,” CVPR, 2023. 3,
6, 18, 19

[131] X. Zhang, J. Guo, P. Yoo, Y. Matsuo, and Y. Iwasawa, “Paste, inpaint
and harmonize via denoising: Subject-driven image editing with pre-
trained diffusion model,” ICASSP, 2024. 3, 6, 18, 19

[132] C. Mou, X. Wang, L. Xie, Y. Wu, J. Zhang, Z. Qi, and Y. Shan, “T2I-
Adapter: Learning adapters to dig out more controllable ability for text-
to-image diffusion models,” in AAAI, 2024. 3, 6, 19

[133] Z. Jiang, C. Mao, Y. Pan, Z. Han, and J. Zhang, “SCEdit: Efficient and
controllable image diffusion generation via skip connection editing,”
CVPR, 2024. 3, 5, 6, 19

[134] C. Qin, S. Zhang, N. Yu, Y. Feng, X. Yang, Y. Zhou, H. Wang, J. C.
Niebles, C. Xiong, S. Savarese, S. Ermon, Y. Fu, and R. Xu, “Unicon-
trol: A unified diffusion model for controllable visual generation in the
wild,” in NeurIPS, 2023. 1, 3, 5, 6, 18, 19, 20

[135] M. Hu, J. Zheng, D. Liu, C. Zheng, C. Wang, D. Tao, and T. Cham,
“Cocktail: Mixing multi-modality controls for text-conditional image
generation,” NeurIPS, 2023. 3, 6, 20

[136] S. Zhao, D. Chen, Y. Chen, J. Bao, S. Hao, L. Yuan, and K. K. Wong,
“Uni-ControlNet: All-in-one control to text-to-image diffusion models,”
in NeurIPS, 2023. 3, 6, 19, 20

[137] S. Xu, Z. Ma, Y. Huang, H. Lee, and J. Chai, “CycleNet: Rethinking
cycle consistency in text-guided diffusion for image manipulation,” in
NeurIPS, 2023. 3, 6, 20

[138] G. Parmar, T. Park, S. Narasimhan, and J. Zhu, “One-step image
translation with text-to-image models,” Arxiv, 2024. 3, 6, 18, 20
[139] X. Jia, Y. Zhao, K. C. K. Chan, Y. Li, H. Zhang, B. Gong, T. Hou,
H. Wang, and Y. Su, “Taming encoder for zero fine-tuning image
customization with text-to-image diffusion models,” ICLR, 2024. 3,
6, 20

[115] H. Lv, J. Xiao, L. Li, and Q. Huang, “Pick-and-Draw: Training-free
semantic guidance for text-to-image personalization,” Arxiv, 2024. 3, 6,
8, 10, 14, 15, 16

[140] J. Shi, W. Xiong, Z. Lin, and H. J. Jung, “InstantBooth: Personalized
text-to-image generation without test-time finetuning,” CVPR, 2024. 3,
6, 20

[116] A. Hertz, K. Aberman, and D. Cohen-Or, “Delta denoising score,” in

ICCV, 2023. 3, 6, 8, 11, 14, 15, 16, 17, 18

[117] H. Nam, G. Kwon, G. Y. Park, and J. C. Ye, “Contrastive denoising
score for text-guided latent diffusion image editing,” CVPR, 2024. 3, 6,
8, 15, 16

[118] H. Chang, J. Chang, and J. C. Ye, “Ground-A-Score: Scaling up the
score distillation for multi-attribute editing,” Arxiv, 2024. 3, 6, 15
[119] T. Brooks, A. Holynski, and A. A. Efros, “Instructpix2pix: Learning to

follow image editing instructions,” in CVPR, 2023. 2, 3, 6, 18, 19, 22

[120] K. Zhang, L. Mo, W. Chen, H. Sun, and Y. Su, “Magicbrush: A
manually annotated dataset for instruction-guided image editing,” in
NeurIPS, 2023. 3, 6, 18

[121] S. Zhang, X. Yang, Y. Feng, C. Qin, C. Chen, N. Yu, Z. Chen, H. Wang,
S. Savarese, S. Ermon, C. Xiong, and R. Xu, “HIVE: harnessing human
feedback for instructional visual editing,” Arxiv, 2023. 3, 6, 18, 19
[122] Z. Geng, B. Yang, T. Hang, C. Li, S. Gu, T. Zhang, J. Bao, Z. Zhang,
H. Hu, D. Chen, and B. Guo, “InstructDiffusion: A generalist modeling
interface for vision tasks,” Arxiv, 2023. 2, 3, 6, 18, 19, 22

[141] R. Gal, M. Arar, Y. Atzmon, A. H. Bermano, G. Chechik, and D. Cohen-
Or, “Encoder-based domain tuning for fast personalization of text-to-
image models,” Arxiv, 2023. 3, 6, 20

[142] Y. Zhou, R. Zhang, T. Sun, and J. Xu, “Enhancing detail preservation for
customized text-to-image generation: A regularization-free approach,”
ICLR, 2024. 3, 6, 20

[143] G. Xiao, T. Yin, W. T. Freeman, F. Durand, and S. Han, “FastComposer:
Tuning-free multi-subject image generation with localized attention,”
Arxiv, 2023. 3, 6, 18, 20, 21

[144] Z. Li, M. Cao, X. Wang, Z. Qi, M. Cheng, and Y. Shan, “PhotoMaker:
Customizing realistic human photos via stacked ID embedding,” Arxiv,
2023. 3, 6, 20

[145] L. Chen, M. Zhao, Y. Liu, M. Ding, Y. Song, S. Wang, X. Wang,
H. Yang, J. Liu, K. Du, and M. Zheng, “PhotoVerse: Tuning-free image
customization with text-to-image diffusion models,” Arxiv, 2023. 3, 6,
20

[146] Q. Wang, X. Bai, H. Wang, Z. Qin, and A. Chen, “InstantID: Zero-shot

identity-preserving generation in seconds,” Arxiv, 2024. 1, 3, 5, 6, 20

[123] S. Sheynin, A. Polyak, U. Singer, Y. Kirstain, A. Zohar, O. Ashual,
D. Parikh, and Y. Taigman, “Emu Edit: Precise image editing via
recognition and generation tasks,” Arxiv, 2023. 3, 6, 19

[147] Y. Wei, Y. Zhang, Z. Ji, J. Bai, L. Zhang, and W. Zuo, “ELITE: encoding
visual concepts into textual embeddings for customized text-to-image
generation,” in ICCV, 2023. 3, 5, 6, 18, 20, 22

[124] T. Fu, W. Hu, X. Du, W. Y. Wang, Y. Yang, and Z. Gan, “Guiding
instruction-based image editing via multimodal large language models,”
ICLR, 2024. 3, 6, 18, 19

[148] D. Li, J. Li, and S. C. H. Hoi, “BLIP-Diffusion: Pre-trained subject
representation for controllable text-to-image generation and editing,” in
NeurIPS, 2023. 3, 6, 18, 20

JOURNAL OF LATEX CLASS FILES, VOL. 14, NO. 8, AUGUST 2015

26

[149] M. Arar, R. Gal, Y. Atzmon, G. Chechik, D. Cohen-Or, A. Shamir, and
A. H. Bermano, “Domain-agnostic tuning-encoder for fast personaliza-
tion of text-to-image models,” in SIGGRAPH, 2023. 3, 6, 20

[178] Y. Huang, J. Huang, Y. Liu, M. Yan, J. Lv, J. Liu, W. Xiong, H. Zhang,
S. Chen, and L. Cao, “Diffusion model-based image editing: A survey,”
Arxiv, 2024. 1, 5, 16

[150] Y. Ma, H. Yang, W. Wang, J. Fu, and J. Liu, “Unified multi-modal latent
diffusion for joint subject and text conditional image generation,” Arxiv,
2023. 3, 6, 20

[151] W. Chen, H. Hu, Y. Li, N. Ruiz, X. Jia, M. Chang, and W. W. Cohen,
“Subject-driven text-to-image generation via apprenticeship learning,”
in NeurIPS, 2023. 3, 6, 20

[152] J. Ma, J. Liang, C. Chen, and H. Lu, “Subject-Diffusion: Open domain
personalized text-to-image generation without test-time fine-tuning,”
Arxiv, 2023. 3, 6, 20

[153] H. Hu, K. C. K. Chan, Y. Su, W. Chen, Y. Li, K. Sohn, Y. Zhao, X. Ben,
B. Gong, W. W. Cohen, M. Chang, and X. Jia, “Instruct-Imagen: Image
generation with multi-modal instruction,” Arxiv, 2024. 3, 5, 6, 20, 21

[154] D. Chen, H. Tennent, and C. Hsu, “ArtAdapter: Text-to-image style
transfer using multi-level style encoder and explicit adaptation,” Arxiv,
2023. 3, 6, 21

[155] K. W. Ng, X. Zhu, Y. Song, and T. Xiang, “Dreamcreature: Crafting
photorealistic virtual creatures from imagination,” Arxiv, 2023. 3, 6, 21
[156] S. Lee, Y. Zhang, S. Wu, and J. Wu, “Language-informed visual concept

learning,” ICLR, 2024. 3, 6, 21

[157] E. Richardson, Y. Alaluf, A. Mahdavi-Amiri, and D. Cohen-Or, “pOps:

Photo-inspired diffusion operators,” Arxiv, 2024. 3, 20, 21

[158] D. Zhou, W. Wang, H. Yan, W. Lv, Y. Zhu, and J. Feng, “Magicvideo:
Efficient video generation with latent diffusion models,” Arxiv, 2022. 2,
3, 21

[159] M. Ku, C. Wei, W. Ren, H. Yang, and W. Chen, “AnyV2V: A plug-and-
play framework for any video-to-video editing tasks,” Arxiv, 2024. 3,
21, 22

[160] P. Esser, J. Chiu, P. Atighehchian, J. Granskog, and A. Germanidis,
“Structure and content-guided video synthesis with diffusion models,”
in ICCV, 2023. 3, 21

[161] F. Liang, B. Wu, J. Wang, L. Yu, K. Li, Y. Zhao, I. Misra, J. Huang,
P. Zhang, P. Vajda, and D. Marculescu, “FlowVid: Taming imperfect
optical flows for consistent video-to-video synthesis,” CVPR, 2024. 3,
21

[162] J. Z. Wu, Y. Ge, X. Wang, S. W. Lei, Y. Gu, Y. Shi, W. Hsu, Y. Shan,
X. Qie, and M. Z. Shou, “Tune-a-video: One-shot tuning of image
diffusion models for text-to-video generation,” in ICCV, 2023. 3, 21

[163] C. Shin, H. Kim, C. H. Lee, S. Lee, and S. Yoon, “Edit-A-Video: single
video editing with object-aware consistency,” ACML, 2024. 3, 21
[164] S. Liu, Y. Zhang, W. Li, Z. Lin, and J. Jia, “Video-P2P: Video editing

with cross-attention control,” CVPR, 2024. 2, 3, 21

[165] C. Qi, X. Cun, Y. Zhang, C. Lei, X. Wang, Y. Shan, and Q. Chen,
“Fatezero: Fusing attentions for zero-shot text-based video editing,” in
ICCV, 2023. 1, 3, 21, 22

[166] O. Bar-Tal, D. Ofri-Amar, R. Fridman, Y. Kasten, and T. Dekel,
“Text2live: Text-driven layered image and video editing,” in ECCV,
2022. 2, 3, 22

[167] P. Couairon, C. Rambour, J. Haugeard, and N. Thome, “VidEdit: Zero-

shot and spatially aware text-driven video editing,” Arxiv, 2023. 3, 22

[168] W. Chai, X. Guo, G. Wang, and Y. Lu, “Stablevideo: Text-driven

consistency-aware diffusion video editing,” in ICCV, 2023. 3, 4, 22

[169] Y. Lee, J. G. Jang, Y. Chen, E. Qiu, and J. Huang, “Shape-aware text-

driven layered video editing,” in CVPR, 2023. 3, 22

[170] S. Chang, H. Chen, and T. Liu, “DiffusionAtlas: High-fidelity consistent

diffusion video editing,” Arxiv, 2023. 3, 22

[171] M. Geyer, O. Bar-Tal, S. Bagon, and T. Dekel, “Tokenflow: Consistent
diffusion features for consistent video editing,” Arxiv, 2023. 2, 3, 4, 21,
22

[172] B. Wu, C. Chuang, X. Wang, Y. Jia, K. Krishnakumar, T. Xiao, F. Liang,
L. Yu, and P. Vajda, “Fairy: Fast parallelized instruction-guided video-
to-video synthesis,” CVPR, 2024. 3, 22

[173] X. Li, C. Ma, X. Yang, and M. Yang, “VidToMe: Video token merging

for zero-shot video editing,” CVPR, 2024. 1, 3, 22

[174] L. Yang, Z. Zhang, Y. Song, S. Hong, R. Xu, Y. Zhao, W. Zhang, B. Cui,
and M. Yang, “Diffusion models: A comprehensive survey of methods
and applications,” ACM Computing Surveys, 2024. 1

[175] P. Cao, F. Zhou, Q. Song, and L. Yang, “Controllable generation with

text-to-image diffusion models: A survey,” Arxiv, 2024. 1

[176] B. B. Moser, A. S. Shanbhag, F. Raue, S. Frolov, S. Palacio, and
A. Dengel, “Diffusion models, image super-resolution and everything:
A survey,” Arxiv, 2024. 1

[177] A. Kazerouni, E. K. Aghdam, M. Heidari, R. Azad, M. Fayyaz,
I. Hacihaliloglu, and D. Merhof, “Diffusion models for medical image
analysis: A comprehensive survey,” Arxiv, 2022. 1

[179] X. Li, Y. Ren, X. Jin, C. Lan, X. Wang, W. Zeng, X. Wang, and
Z. Chen, “Diffusion models for image restoration and enhancement -
A comprehensive survey,” Arxiv, 2023. 1

[180] C. Meng, Y. He, Y. Song, J. Song, J. Wu, J. Zhu, and S. Ermon,
“Sdedit: Guided image synthesis and editing with stochastic differential
equations,” in ICLR, 2022. 1, 11, 22

[181] D. Podell, Z. English, K. Lacey, A. Blattmann, T. Dockhorn, J. M¨uller,
J. Penna, and R. Rombach, “SDXL: improving latent diffusion models
for high-resolution image synthesis,” Arxiv, 2023. 2, 4, 5, 8, 16, 21

[182] H. Ye, J. Zhang, S. Liu, X. Han, and W. Yang, “IP-Adapter: Text
compatible image prompt adapter for text-to-image diffusion models,”
Arxiv, 2023. 2, 18, 20, 22

[183] Y. Zhao, H. Ding, H. Huang, and N.-M. Cheung, “A closer look at

few-shot image generation,” in CVPR, 2022. 3

[184] M. Wang, H. Ding, J. H. Liew, J. Liu, Y. Zhao, and Y. Wei, “SegRe-
finer: Towards model-agnostic segmentation refinement with discrete
diffusion process,” in NeurIPS, 2023. 3

[185] J. Song, C. Meng, and S. Ermon, “Denoising diffusion implicit models,”

in ICLR, 2021. 4, 10, 11

[186] J. Ho and T. Salimans, “Classifier-free diffusion guidance,” NeurIPS,

2022. 4, 8, 10, 13, 21

[187] P. Dhariwal and A. Q. Nichol, “Diffusion models beat gans on image

synthesis,” in NeurIPS, 2021. 4, 10, 13

[188] Z. Wang, “Score-based generative modeling through backward stochas-

tic differential equations: Inversion and generation,” ICLR, 2021. 4

[189] Y. Song and S. Ermon, “Generative modeling by estimating gradients

of the data distribution,” in NeurIPS, 2019. 4

[190] T. Karras, M. Aittala, T. Aila, and S. Laine, “Elucidating the design
space of diffusion-based generative models,” in NeurIPS, 2022. 4
[191] A. Q. Nichol, P. Dhariwal, A. Ramesh, P. Shyam, P. Mishkin, B. Mc-
Grew, I. Sutskever, and M. Chen, “GLIDE: towards photorealistic image
generation and editing with text-guided diffusion models,” in ICML,
2022. 4, 18, 19

[192] C. Lin, J. Gao, L. Tang, T. Takikawa, X. Zeng, X. Huang, K. Kreis,
S. Fidler, M. Liu, and T. Lin, “Magic3d: High-resolution text-to-3d
content creation,” in CVPR, 2023. 4

[193] C. Liu, H. Ding, and X. Jiang, “GRES: Generalized referring expression

segmentation,” in CVPR, 2023. 4, 6

[194] Y. Shi, P. Wang, J. Ye, M. Long, K. Li, and X. Yang, “MVDream:

Multi-view diffusion for 3d generation,” Arxiv, 2023. 4

[195] Z. Wang, C. Lu, Y. Wang, F. Bao, C. Li, H. Su, and J. Zhu, “Prolific-
dreamer: High-fidelity and diverse text-to-3d generation with variational
score distillation,” in NeurIPS, 2023. 4

[196] A. Radford, J. W. Kim, C. Hallacy, A. Ramesh, G. Goh, S. Agarwal,
G. Sastry, A. Askell, P. Mishkin, J. Clark, G. Krueger, and I. Sutskever,
“Learning transferable visual models from natural language supervi-
sion,” in ICML, 2021. 4, 5, 8, 10, 14, 19, 20, 22

[197] C. Raffel, N. Shazeer, A. Roberts, K. Lee, S. Narang, M. Matena,
Y. Zhou, W. Li, and P. J. Liu, “Exploring the limits of transfer learning
with a unified text-to-text transformer,” JMLR, 2020. 4, 8

[198] J. Devlin, M. Chang, K. Lee, and K. Toutanova, “BERT: pre-training of
deep bidirectional transformers for language understanding,” in NAACL-
HLT, 2019. 4

[199] A. Vaswani, N. Shazeer, N. Parmar, J. Uszkoreit, L. Jones, A. N. Gomez,
L. Kaiser, and I. Polosukhin, “Attention is all you need,” in NeurIPS,
2017. 4

[200] J. Chen, J. Yu, C. Ge, L. Yao, E. Xie, Y. Wu, Z. Wang, J. T.
Kwok, P. Luo, H. Lu, and Z. Li, “Pixart-α: Fast training of diffusion
transformer for photorealistic text-to-image synthesis,” ICLR, 2024. 4

[201] P. Esser, R. Rombach, and B. Ommer, “Taming transformers for high-

resolution image synthesis,” in CVPR, 2021. 4

[202] A. van den Oord, O. Vinyals, and K. Kavukcuoglu, “Neural discrete

representation learning,” in NeurIPS, 2017. 4

[203] O. Ronneberger, P. Fischer, and T. Brox, “U-Net: Convolutional net-

works for biomedical image segmentation,” in MICCAI, 2015. 4, 19

[204] S. Ryu, “Low-rank adaptation for fast text-to-image diffusion fine-
tuning,” URL https://github.com/cloneofsimo/lora. 6, 9, 13, 22
[205] K. Sohn, L. Jiang, J. Barber, K. Lee, N. Ruiz, D. Krishnan, H. Chang,
Y. Li, I. Essa, M. Rubinstein, Y. Hao, G. Entis, I. Blok, and D. C. Chin,
“StyleDrop: Text-to-image synthesis of any style,” in NeurIPS, 2023. 6,
8, 9

[206] T. Li, M. Ku, C. Wei, and W. Chen, “DreamEdit: Subject-driven image

editing,” TMLR, 2023. 6, 13, 15, 16

JOURNAL OF LATEX CLASS FILES, VOL. 14, NO. 8, AUGUST 2015

27

[207] T. Lin, M. Maire, S. J. Belongie, J. Hays, P. Perona, D. Ramanan,
P. Doll´ar, and C. L. Zitnick, “Microsoft COCO: common objects in
context,” in ECCV, 2014. 6

[234] F. Yu, H. Chen, X. Wang, W. Xian, Y. Chen, F. Liu, V. Madhavan,
and T. Darrell, “BDD100K: A diverse driving dataset for heterogeneous
multitask learning,” in CVPR, 2020. 6

[208] H. Caesar, J. R. R. Uijlings, and V. Ferrari, “Coco-stuff: Thing and stuff

[235] Z. Liu, P. Luo, X. Wang, and X. Tang, “Deep learning face attributes in

classes in context,” in CVPR, 2018. 6

the wild,” in ICCV, 2015. 6, 20

[209] M. Andriluka, L. Pishchulin, P. Gehler, and B. Schiele, “2d human pose
estimation: New benchmark and state of the art analysis,” in CVPR,
2014. 6

[210] J. Li, C. Wang, H. Zhu, Y. Mao, H.-S. Fang, and C. Lu, “Crowdpose:
Efficient crowded scenes pose estimation and a new benchmark,” in
CVPR, 2019. 6

[211] J. Wu, H. Zheng, B. Zhao, Y. Li, B. Yan, R. Liang, W. Wang, S. Zhou,
G. Lin, Y. Fu et al., “Ai challenger: A large-scale dataset for going
deeper in image understanding,” Arxiv, 2017. 6

[212] C. Wu, Z. Lin, S. Cohen, T. Bui, and S. Maji, “Phrasecut: Language-
based image segmentation in the wild,” in Proceedings of the IEEE/CVF
Conference on Computer Vision and Pattern Recognition, 2020, pp.
10 216–10 225. 6

[213] A. Kirillov, E. Mintun, N. Ravi, H. Mao, C. Rolland, L. Gustafson,
T. Xiao, S. Whitehead, A. C. Berg, W. Lo, P. Doll´ar, and R. B. Girshick,
“Segment anything,” in ICCV, 2023. 6, 9, 21, 22

[214] A. Kuznetsova, H. Rom, N. Alldrin, J. R. R. Uijlings, I. Krasin, J. Pont-
Tuset, S. Kamali, S. Popov, M. Malloci, T. Duerig, and V. Ferrari, “The
open images dataset V4: unified image classification, object detection,
and visual relationship detection at scale,” IJCV, 2018. 6, 20

[215] L. Yu, P. Poirson, S. Yang, A. C. Berg, and T. L. Berg, “Modeling

context in referring expressions,” in ECCV, 2016. 6

[216] X. Lai, Z. Tian, Y. Chen, Y. Li, Y. Yuan, S. Liu, and J. Jia, “Lisa: Rea-
soning segmentation via large language model,” in Proceedings of the
IEEE/CVF Conference on Computer Vision and Pattern Recognition,
2024, pp. 9579–9589. 6

[236] F. Yu, Y. Zhang, S. Song, A. Seff, and J. Xiao, “LSUN: construction
of a large-scale image dataset using deep learning with humans in the
loop,” Arxiv, 2015. 6, 20

[237] T. Karras, S. Laine, and T. Aila, “A style-based generator architecture

for generative adversarial networks,” in CVPR, 2019. 6, 15

[238] T. Karras, T. Aila, S. Laine, and J. Lehtinen, “Progressive growing of
gans for improved quality, stability, and variation,” in ICLR, 2018. 6,
20

[239] W. R. Tan, C. S. Chan, H. E. Aguirre, and K. Tanaka, “Improved artgan

for conditional synthesis of natural image and artwork,” TIP, 2018. 6

[240] K. K¨arkk¨ainen and J. Joo, “Fairface: Face attribute dataset for balanced
race, gender, and age for bias measurement and mitigation,” in WACV,
2021. 6

[241] Y. Zheng, H. Yang, T. Zhang, J. Bao, D. Chen, Y. Huang, L. Yuan,
D. Chen, M. Zeng, and F. Wen, “General facial representation learning
in a visual-linguistic manner,” in CVPR, 2022. 6

[242] O. Russakovsky, J. Deng, H. Su, J. Krause, S. Satheesh, S. Ma,
Z. Huang, A. Karpathy, A. Khosla, M. S. Bernstein, A. C. Berg, and
L. Fei-Fei, “Imagenet large scale visual recognition challenge,” IJCV,
2015. 6, 20

[243] M. Li, Z. L. Lin, R. Mech, E. Yumer, and D. Ramanan, “Photo-
sketching: Inferring contour drawings from images,” in WACV, 2019.
6

[244] C. Wah, S. Branson, P. Welinder, P. Perona, and S. Belongie, “The

caltech-ucsd birds-200-2011 dataset,” 2011. 6

[245] A. Khosla, N. Jayadevaprakash, B. Yao, and F.-F. Li, “Novel dataset for

[217] H. Liu, C. Li, Q. Wu, and Y. J. Lee, “Visual instruction tuning,” in

fine-grained image categorization: Stanford dogs,” in FGVC, 2011. 6

NeurIPS, 2023. 6, 19

[218] R. Krishna, Y. Zhu, O. Groth, J. Johnson, K. Hata, J. Kravitz, S. Chen,
Y. Kalantidis, L. Li, D. A. Shamma, M. S. Bernstein, and L. Fei-Fei,
“Visual genome: Connecting language and vision using crowdsourced
dense image annotations,” IJCV, 2017. 6

[246] O. Avrahami, D. Lischinski, and O. Fried, “Blended diffusion for text-

driven editing of natural images,” in CVPR, 2022. 5, 12

[247] A. Lugmayr, M. Danelljan, A. Romero, F. Yu, R. Timofte, and L. V.
Gool, “RePaint: Inpainting using denoising diffusion probabilistic mod-
els,” in CVPR, 2022. 5, 12

[219] B. GWERN, “Danbooru2021: A large-scale crowdsourced and tagged

[248] A. Hertz, A. Voynov, S. Fruchter, and D. Cohen-Or, “Style aligned

anime illustration dataset.” 6

[220] N. Xu, L. Yang, Y. Fan, D. Yue, Y. Liang, J. Yang, and T. Huang,
“Youtube-vos: A large-scale video object segmentation benchmark,”
Arxiv, 2018. 6

[221] L. Yang, Y. Fan, and N. Xu, “Video instance segmentation,” in ICCV,

2019. 6

[222] W. Wang, M. Feiszli, H. Wang, and D. Tran, “Unidentified video
objects: A benchmark for dense, open-world segmentation,” in ICCV,
2021. 6

[223] H. Ding, C. Liu, S. He, X. Jiang, P. H. S. Torr, and S. Bai, “MOSE: A
new dataset for video object segmentation in complex scenes,” in ICCV,
2023. 6

[224] J. Miao, X. Wang, Y. Wu, W. Li, X. Zhang, Y. Wei, and Y. Yang, “Large-
scale video panoptic segmentation in the wild: A benchmark,” in CVPR,
2022. 6

[225] A. Athar, J. Luiten, P. Voigtlaender, T. Khurana, A. Dave, B. Leibe, and
D. Ramanan, “BURST: A benchmark for unifying object recognition,
segmentation and tracking in video,” in WACV, 2023. 6

[226] X. Yu, M. Xu, Y. Zhang, H. Liu, C. Ye, Y. Wu, Z. Yan, C. Zhu, Z. Xiong,
T. Liang, G. Chen, S. Cui, and X. Han, “Mvimgnet: A large-scale
dataset of multi-view images,” in CVPR, 2023. 6

[227] S. Choi, S. Park, M. Lee, and J. Choo, “VITON-HD: high-resolution
virtual try-on via misalignment-aware normalization,” in CVPR, 2021.
6

[228] N. Zheng, X. Song, Z. Chen, L. Hu, D. Cao, and L. Nie, “Virtually
trying on new clothing with arbitrary poses,” in ACM, 2019. 6
[229] A. Borji, D. N. Sihite, and L. Itti, “Salient object detection: A bench-

mark,” in ECCV, 2012. 6

[230] L. Wang, H. Lu, Y. Wang, M. Feng, D. Wang, B. Yin, and X. Ruan,
“Learning to detect salient objects with image-level supervision,” in
CVPR, 2017. 6

[231] W. Cong, J. Zhang, L. Niu, L. Liu, Z. Ling, W. Li, and L. Zhang,
“Dovenet: Deep image harmonization via domain verification,” in
CVPR, 2020. 6

[232] A. Gupta, P. Doll´ar, and R. B. Girshick, “LVIS: A dataset for large

vocabulary instance segmentation,” in CVPR, 2019. 6

image generation via shared attention,” Arxiv, 2023. 5

[249] R. Zhang, P. Isola, A. A. Efros, E. Shechtman, and O. Wang, “The
unreasonable effectiveness of deep features as a perceptual metric,” in
CVPR, 2018. 5, 14

[250] M. Heusel, H. Ramsauer, T. Unterthiner, B. Nessler, and S. Hochreiter,
“Gans trained by a two time-scale update rule converge to a local nash
equilibrium,” in NeurIPS, 2017. 5

[251] R. Gal, O. Patashnik, H. Maron, A. H. Bermano, G. Chechik, and
D. Cohen-Or, “Stylegan-nada: Clip-guided domain adaptation of image
generators,” TOG, 2022. 7, 13, 14, 22

[252] W. Xia, Y. Zhang, Y. Yang, J. Xue, B. Zhou, and M. Yang, “GAN

inversion: A survey,” PAMI, 2023. 8

[253] P. Zhu, R. Abdal, Y. Qin, and P. Wonka, “Improved stylegan embedding:

Where are the good latents?” Arxiv, 2020. 8

[254] G. Ilharco, M. Wortsman, R. Wightman, C. Gordon, N. Carlini, R. Taori,
A. Dave, V. Shankar, H. Namkoong, J. Miller, H. Hajishirzi, A. Farhadi,
and L. Schmidt, “Openclip,” Jan. 2024. 8

[255] Y. Gu, X. Wang, J. Z. Wu, Y. Shi, Y. Chen, Z. Fan, W. Xiao, R. Zhao,
S. Chang, W. Wu, Y. Ge, Y. Shan, and M. Z. Shou, “Mix-of-show:
Decentralized low-rank adaptation for multi-concept customization of
diffusion models,” in NeurIPS, 2023. 8, 9

[256] O. Rippel, M. A. Gelbart, and R. P. Adams, “Learning ordered repre-

sentations with nested dropout,” in ICML, 2014. 9

[257] J. Lee, K. Cho, and D. Kiela, “Countering language drift via visual

grounding,” in EMNLP, 2019. 9, 22

[258] Y. Lu, S. Singhal, F. Strub, A. C. Courville, and O. Pietquin, “Counter-

ing language drift with seeded iterated learning,” in ICML, 2020. 9

[259] B. Wallace, M. Dang, R. Rafailov, L. Zhou, A. Lou, S. Purushwalkam,
S. Ermon, C. Xiong, S. Joty, and N. Naik, “Diffusion model alignment
using direct preference optimization,” Arxiv, 2023. 9

[260] J. Li, D. Li, S. Savarese, and S. C. H. Hoi, “BLIP-2: bootstrapping
language-image pre-training with frozen image encoders and large
language models,” in ICML, 2023. 9, 19, 20, 21, 22

[261] X. Li, H. Ding, H. Yuan, W. Zhang, J. Pang, G. Cheng, K. Chen, Z. Liu,
and C. C. Loy, “Transformer-based visual segmentation: A survey,”
arXiv:2304.09854, 2023. 9

[233] M. Bijelic, T. Gruber, F. Mannan, F. Kraus, W. Ritter, K. Dietmayer,
and F. Heide, “Seeing through fog without seeing fog: Deep multimodal
sensor fusion in unseen adverse weather,” in CVPR, 2020. 6

[262] H. Ding, X. Jiang, B. Shuai, A. Q. Liu, and G. Wang, “Semantic
correlation promoted shape-variant context for segmentation,” in CVPR,
2019. 9

28

[290] D. Valevski, D. Lumen, Y. Matias, and Y. Leviathan, “Face0: Instanta-
neously conditioning a text-to-image model on a face,” in SIGGRAPH,
2023. 20

[291] N. Ruiz, Y. Li, V. Jampani, W. Wei, T. Hou, Y. Pritch, N. Wadhwa,
M. Rubinstein, and K. Aberman, “HyperDreamBooth: Hypernetworks
for fast personalization of text-to-image models,” Arxiv, 2023. 20, 22

[292] Z. Chen, S. Fang, W. Liu, Q. He, M. Huang, and Z. Mao, “Dreami-
dentity: Enhanced editability for efficient face-identity preserved image
generation,” in AAAI, 2024. 20

[293] W. Chen, H. Hu, C. Saharia, and W. W. Cohen, “Re-imagen: Retrieval-

augmented text-to-image generator,” in ICLR, 2023. 20

[294] S. Liu, Z. Zeng, T. Ren, F. Li, H. Zhang, J. Yang, C. Li, J. Yang,
H. Su, J. Zhu, and L. Zhang, “Grounding DINO: marrying DINO with
grounded pre-training for open-set object detection,” Arxiv, 2023. 21

[295] Y. Li, H. Liu, Q. Wu, F. Mu, J. Yang, J. Gao, C. Li, and Y. J.
Lee, “GLIGEN: open-set grounded text-to-image generation,” in CVPR,
2023. 21

[296] S. Liu and W. Deng, “Very deep convolutional neural network based
image classification using small training sample size,” in ACPR, 2015.
21

[297] M. Caron, H. Touvron, I. Misra, H. J´egou, J. Mairal, P. Bojanowski, and
A. Joulin, “Emerging properties in self-supervised vision transformers,”
in ICCV, 2021. 21

[298] L. Khachatryan, A. Movsisyan, V. Tadevosyan, R. Henschel, Z. Wang,
S. Navasardyan, and H. Shi, “Text2video-zero: Text-to-image diffusion
models are zero-shot video generators,” in ICCV, 2023. 21

[299] Z. Hu and D. Xu, “VideoControlNet: A motion-guided video-to-video
translation framework by using diffusion model with controlnet,” Arxiv,
2023. 21

[300] M. Zhao, R. Wang, F. Bao, C. Li, and J. Zhu, “ControlVideo: Adding
conditional control for one shot text-to-video editing,” Arxiv, 2023. 21
[301] H. Jeong and J. C. Ye, “Ground-A-Video: Zero-shot grounded video
editing using text-to-image diffusion models,” ICLR, 2024. 21
[302] S. Zhang, J. Wang, Y. Zhang, K. Zhao, H. Yuan, Z. Qin, X. Wang,
D. Zhao, and J. Zhou, “I2VGen-XL: High-quality image-to-video
synthesis via cascaded diffusion models,” CoRR, 2023. 21

[303] H. Xu, J. Zhang, J. Cai, H. Rezatofighi, F. Yu, D. Tao, and A. Geiger,
“Unifying flow, stereo and depth estimation,” PAMI, 2023. 21
[304] W. Wang, K. Xie, Z. Liu, H. Chen, Y. Cao, X. Wang, and C. Shen,
“Zero-shot video editing using off-the-shelf image diffusion models,”
Arxiv, 2023. 21

[305] S. Yang, Y. Zhou, Z. Liu, and C. C. Loy, “Rerender A video: Zero-shot
text-guided video-to-video translation,” in SIGGRAPH, 2023. 22
[306] H. Xu, J. Zhang, J. Cai, H. Rezatofighi, and D. Tao, “Gmflow: Learning

optical flow via global matching,” in CVPR, 2022. 22

[307] Y. Kasten, D. Ofri, O. Wang, and T. Dekel, “Layered neural atlases for

consistent video editing,” TOG, 2021. 22

[308] B. Cheng, I. Misra, A. G. Schwing, A. Kirillov, and R. Girdhar,
“Masked-attention mask transformer for universal image segmentation,”
in CVPR, 2022. 22

[309] H. Ding, X. Jiang, B. Shuai, A. Q. Liu, and G. Wang, “Context
contrasted feature and gated multi-scale aggregation for scene segmen-
tation,” in CVPR, 2018. 22

[310] P. Truong, M. Danelljan, F. Yu, and L. V. Gool, “Probabilistic warp con-
sistency for weakly-supervised semantic correspondences,” in CVPR,
2022. 22

[311] D. Bolya, C. Fu, X. Dai, P. Zhang, C. Feichtenhofer, and J. Hoffman,

“Token merging: Your vit but faster,” in ICLR, 2023. 22

[312] Z. Teed and J. Deng, “RAFT: recurrent all-pairs field transforms for

optical flow (extended abstract),” in IJCAI, 2021. 22

JOURNAL OF LATEX CLASS FILES, VOL. 14, NO. 8, AUGUST 2015

[263] L. Dinh, D. Krueger, and Y. Bengio, “NICE: non-linear independent

components estimation,” in ICLR, 2015. 11

[264] L. Dinh, J. Sohl-Dickstein, and S. Bengio, “Density estimation using

real NVP,” in ICLR, 2017. 11

[265] S. Chen and J. Huang, “FEC: three finetuning-free methods to enhance

consistency for real image editing,” Arxiv, 2023. 12

[266] J. Johnson, A. Alahi, and L. Fei-Fei, “Perceptual losses for real-time

style transfer and super-resolution,” in ECCV, 2016. 13, 14

[267] G. Kim, T. Kwon, and J. C. Ye, “Diffusionclip: Text-guided diffusion
models for robust image manipulation,” in CVPR, 2022. 14, 18
[268] G. Kwon and J. C. Ye, “Diffusion-based image translation using
disentangled style and content representation,” in ICLR, 2023. 14
[269] H. Liu, C. Xu, Y. Yang, L. Zeng, and S. He, “Drag your noise:
Interactive point-based editing via diffusion semantic propagation,”
CVPR, 2024. 14

[270] G. Y. Park, J. Kim, B. Kim, S. W. Lee, and J. C. Ye, “Energy-based
cross attention for bayesian context update in text-to-image diffusion
models,” in NeurIPS, 2023. 14

[271] P. Ling, L. Chen, P. Zhang, H. Chen, and Y. Jin, “FreeDrag: Point
tracking is not what you need for interactive point-based image editing,”
Arxiv, 2023. 14

[272] X. Pan, A. Tewari, T. Leimk¨uhler, L. Liu, A. Meka, and C. Theobalt,
“Drag your GAN: interactive point-based manipulation on the genera-
tive image manifold,” in SIGGRAPH, 2023. 15

[273] B. Mildenhall, P. P. Srinivasan, M. Tancik, J. T. Barron, R. Ramamoor-
thi, and R. Ng, “Nerf: Representing scenes as neural radiance fields for
view synthesis,” in ECCV, 2020. 15

[274] K. Preechakul, N. Chatthee, S. Wizadwongsa, and S. Suwajanakorn,
“Diffusion autoencoders: Toward a meaningful and decodable represen-
tation,” in CVPR, 2022. 18

[275] N. Huang, Y. Zhang, F. Tang, C. Ma, H. Huang, Y. Zhang, W. Dong,
and C. Xu, “DiffStyler: Controllable dual diffusion for text-driven image
stylization,” TNNLS, 2024. 18

[276] M. Zhao, F. Bao, C. Li, and J. Zhu, “EGSDE: unpaired image-to-
image translation via energy-guided stochastic differential equations,”
in NeurIPS, 2022. 18

[277] T. B. Brown, B. Mann, N. Ryder, M. Subbiah, J. Kaplan, P. Dhariwal,
A. Neelakantan, P. Shyam, G. Sastry, A. Askell, S. Agarwal, A. Herbert-
Voss, G. Krueger et al., “Language models are few-shot learners,” in
NeurIPS, 2020. 18

[278] L. Ouyang, J. Wu, X. Jiang, D. Almeida, C. L. Wainwright, P. Mishkin,
C. Zhang, S. Agarwal, K. Slama, A. Ray, J. Schulman, J. Hilton,
F. Kelton, L. Miller, M. Simens, A. Askell, P. Welinder, P. F. Christiano,
J. Leike, and R. Lowe, “Training language models to follow instructions
with human feedback,” in NeurIPS, 2022. 19

[279] H. Ding, C. Liu, S. Wang, and X. Jiang, “Vision-language transformer

and query generation for referring segmentation,” in ICCV, 2021. 19

[280] J. Wu, X. Li, S. Xu, H. Yuan, H. Ding, Y. Yang, X. Li, J. Zhang,
Y. Tong, X. Jiang et al., “Towards open vocabulary learning: A survey,”
IEEE TPAMI, 2024. 19

[281] H. Ding, C. Liu, S. Wang, and X. Jiang, “VLT: Vision-language
transformer and query generation for referring segmentation,” IEEE
TPAMI, 2023. 19

[282] M. Oquab, T. Darcet, T. Moutakanni, H. Vo, M. Szafraniec, V. Khalidov,
P. Fernandez, D. Haziza, F. Massa, A. El-Nouby et al., “DINOv2:
Learning robust visual features without supervision,” TMLR, 2023. 19
[283] P. Isola, J. Zhu, T. Zhou, and A. A. Efros, “Image-to-image translation

with conditional adversarial networks,” in CVPR, 2017. 19

[284] J. Zhu, T. Park, P. Isola, and A. A. Efros, “Unpaired image-to-image
translation using cycle-consistent adversarial networks,” in ICCV, 2017.
19, 20

[285] S. Xie and Z. Tu, “Holistically-nested edge detection,” in ICCV, 2015.

19, 22

[286] Z. Cao, G. Hidalgo, T. Simon, S. Wei, and Y. Sheikh, “Openpose:
Realtime multi-person 2d pose estimation using part affinity fields,”
PAMI, 2021. 19

[287] R. Ranftl, K. Lasinger, D. Hafner, K. Schindler, and V. Koltun, “Towards
robust monocular depth estimation: Mixing datasets for zero-shot cross-
dataset transfer,” PAMI, 2022. 19, 21

[288] N. Shazeer, A. Mirhoseini, K. Maziarz, A. Davis, Q. V. Le, G. E. Hinton,
and J. Dean, “Outrageously large neural networks: The sparsely-gated
mixture-of-experts layer,” in ICLR, 2017. 20

[289] S. Luo, Y. Tan, L. Huang, J. Li, and H. Zhao, “Latent Consistency
Models: Synthesizing high-resolution images with few-step inference,”
Arxiv, 2023. 20

