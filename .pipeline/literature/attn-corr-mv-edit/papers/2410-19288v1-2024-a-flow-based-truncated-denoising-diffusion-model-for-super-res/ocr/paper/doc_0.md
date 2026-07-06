Medical Image Analysis (2024)

Contents lists available at ScienceDirect

Medical Image Analysis

journal homepage: www.elsevier.com/locate/media

A Flow-based Truncated Denoising Diffusion Model for Super-resolution Magnetic
Resonance Spectroscopic Imaging

4
2
0
2

Siyuan Donga,∗, Zhuotong Caib,i,∗, Gilbert Hangelc,d, Wolfgang Bognerc, Georg Widhalmd, Yaqing Huange, Qinghao Liangb,
Chenyu Youa, Chathura Kumaragamagef, Robert K. Fulbrightf, Amit Mahajanf, Amin Karbasia,g,h, John A. Onofreyf, Robin A. de
Graafb,f, James S. Duncana,b,f,∗

aDepartment of Electrical Engineering, Yale University, New Haven, CT, USA
bDepartment of Biomedical Engineering, Yale University, New Haven, CT, USA
cDepartment of Biomedical Imaging and Image-Guided Therapy, Highfield MR Center, Medical University of Vienna, Vienna, Austria
dDepartment of Neurosurgery, Medical University of Vienna, Vienna, Austria
eDepartment of Pathology, Yale University, New Haven, CT, USA
fDepartment of Radiology and Biomedical Imaging, Yale University, New Haven, CT, USA
gDepartment of Computer Science, Yale University, New Haven, CT, USA
hDepartment of Statistics and Data Science, Yale University, New Haven, CT, USA
iInstitute of Artificial Intelligence and Robotics, Xi’an Jiaotong University, Xi’an, China

t
c
O
5
2

]

V

I
.
s
s
e
e
[

1
v
8
8
2
9
1
.
0
1
4
2
:
v
i
X
r
a

A R T I C L E I N F O

Article history:
Received xxx
Received in final form xxx
Accepted xxx
Available online xxx

Communicated by xxx

2000 MSC: 41A05, 41A10, 65D05,
65D17

Keywords: MR Spectroscopic Imag-
ing, Super-resolution, Diffusion Models,
Normalizing Flow

A B S T R A C T

Magnetic Resonance Spectroscopic Imaging (MRSI) is a non-invasive imaging tech-
nique for studying metabolism and has become a crucial tool for understanding neu-
rological diseases, cancers and diabetes. High spatial resolution MRSI is needed to
characterize lesions, but in practice MRSI is acquired at low resolution due to time
and sensitivity restrictions caused by the low metabolite concentrations. Therefore,
there is an imperative need for a post-processing approach to generate high-resolution
MRSI from low-resolution data that can be acquired fast and with high sensitivity. Deep
learning-based super-resolution methods provided promising results for improving the
spatial resolution of MRSI, but they still have limited capability to generate accurate
and high-quality images. Recently, diffusion models have demonstrated superior learn-
ing capability than other generative models in various tasks, but sampling from dif-
fusion models requires iterating through a large number of diffusion steps, which is
time-consuming. This work introduces a Flow-based Truncated Denoising Diffusion
Model (FTDDM) for super-resolution MRSI, which shortens the diffusion process by
truncating the diffusion chain, and the truncated steps are estimated using a normalizing
flow-based network. The network is conditioned on upscaling factors to enable multi-
scale super-resolution. To train and evaluate the deep learning models, we developed
a 1H-MRSI dataset acquired from 25 high-grade glioma patients. We demonstrate that
FTDDM outperforms existing generative models while speeding up the sampling pro-
cess by over 9-fold compared to the baseline diffusion model. Neuroradiologists’ evalu-
ations confirmed the clinical advantages of our method, which also supports uncertainty
estimation and sharpness adjustment, extending its potential clinical applications.

© 2024 Elsevier B. V. All rights reserved.

 
 
 
 
 
 
2

1. Introduction

Siyuan Dong et al. / Medical Image Analysis (2024)

Magnetic Resonance Spectroscopic Imaging (MRSI) is a
non-invasive imaging technique for studying metabolism within
the body. Since the study of metabolism plays a key role in
understanding a range of diseases including neurodegenerative
diseases, cancers and diabetes, MRSI has become a valuable
clinical and preclinical tool. MRSI is feasible on any nucleus
possessing nuclear spin, and the most commonly used nucleus
for in vivo MRSI is proton (1H) due to its high nuclear mag-
netic resonance (NMR) sensitivity and abundance in metabo-
lites (De Graaf, 2019).

High spatial resolution MRSI is needed to characterize small
lesions and intra-lesion heterogeneity. However, in practice,
MRSI is acquired at low resolution due to time and sensitiv-
ity restrictions caused by the low metabolite concentrations. To
achieve a satisfactory signal-to-noise ratio (SNR) with clinical
practice, which often employs 3T scanners and mandates ac-
ceptable scan times, the spatial resolution of 1H-MRSI is of-
ten restricted to approximately 1×1×1 cm3. While advance-
ments in hardware and acceleration techniques have been note-
worthy (Bogner et al., 2021), achieving high-resolution MRSI
through stronger magnetic fields (e.g., 7T) or extended scan
times remains largely impractical for routine clinical use, espe-
cially on established 3T MRI systems. Therefore, developing
a post-processing approach to generate high-resolution MRSI
from low-resolution scans will greatly benefit its clinical appli-
cations.

Traditional post-processing approaches for super-resolution
MRSI primarily employ model-based regularization, which in-
corporates high-resolution anatomical information from cor-
responding MRI scans and enforces spatial smoothness us-
ing total variation distance (Lam and Liang, 2014; Jain et al.,
2017; Kasten et al., 2016; Hangel et al., 2019). However,
there are a few problems with these regularization-based meth-
ods: (1) While a correlation exists between MRI intensity and
MRSI metabolite concentrations, MRIs lack metabolic infor-
mation. For this reason, over-reliance on MRI-based regulariza-
tion might bias the resulting high-resolution MRSI towards the
MRI (Dong et al., 2023). (2) Handcrafted regularizations, such
as total variation distance, do not truthfully reflect the intrinsic
characteristics of high-resolution MRSI, potentially leading to
over-smoothed results. (3) Each new acquisition needs to un-
dergo an optimization process, which is time-consuming.

Deep learning has shown great potential in super-resolution
tasks for medical imaging (Li et al., 2021) and can effectively
circumvent the limitations of conventional techniques. The
first deep learning method for super-resolution MRSI (Iqbal
et al., 2019) utilized a Dense UNet to map low-resolution MRSI
metabolic maps to higher resolution ones by incorporating
anatomical information from T1 MRI. However, due to the ab-
sence of a public MRSI training dataset, these metabolic maps
were synthesized from MRI, which has a fundamental issue that

∗Corresponding author at: 300 Cedar Street, New Haven, CT, 06519
e-mail: s.dong@yale.edu (Siyuan Dong), zhuotong.cai@yale.edu

(Zhuotong Cai), james.duncan@yale.edu (James S. Duncan)

the simulated MRSI may not authentically capture all metabo-
lite characteristics. To address this issue, Dong et al. (2021) in-
troduced an in vivo 1H-MRSI dataset acquired from high-grade
glioma patients to train a super-resolution MRSI network. This
work aimed to restore high-resolution details and enhance vi-
sual quality by applying adversarial loss, which was also ex-
plored in subsequent research (Dong et al., 2022b; Li et al.,
2022b).
Imposing adversarial loss (Wang et al., 2020; Chen
et al., 2024a) via Generative Adversarial Networks (GAN)
(Goodfellow et al., 2020) is often subject to training instability
and mode-collapse. To more accurately learn the distribution
of high-resolution MRSI images, Dong et al. (2022c) proposed
a normalizing flow-based network. This framework learns the
target distribution via likelihood maximization, which makes
the training more stable and interpretable, outperforming GAN-
based approaches. Nonetheless, the flow-based methods must
be implemented by invertible neural networks (Ardizzone et al.,
2018; Lugmayr et al., 2020; Liang et al., 2021; Dong et al.,
2022a; Chen et al., 2024b), which has constrained architecture
and limit the learning capability.

Recently, diffusion models (Sohl-Dickstein et al., 2015; Ho
et al., 2020; Song and Ermon, 2019; Song et al., 2020) have
demonstrated superior learning capability than other generative
models in a range of tasks (Dhariwal and Nichol, 2021; Yang
et al., 2022). Diffusion models can be used to learn conditional
image distributions for image-to-image translation tasks, such
as image super-resolution (Saharia et al., 2022; Li et al., 2022a)
and MRI reconstruction (Chung and Ye, 2022; Peng et al., 2022;
Kazerouni et al., 2022). A popular subclass of diffusion mod-
els is called Denoising Diffusion Probabilistic Model (DDPM)
(Ho et al., 2020; Nichol and Dhariwal, 2021), which involves
a forward diffusion process and a reverse diffusion process.
The forward diffusion process gradually perturbs the target im-
ages with Gaussian noise through a large number of diffusion
steps until a pure Gaussian noise is obtained. During the re-
verse diffusion process, a neural network retraces this process,
training to revert the Gaussian noise back to the original im-
age by gradually eliminating the noise. However, an inherent
problem with diffusion models is that the sampling process, or
the reverse diffusion process, requires iterating through a large
number of diffusion steps, typically in the thousands, which is
time-consuming. This lengthy process is due to the need to in-
ject only a small amount of noise in each step to ensure that
the forward and reverse processes have approximately the same
functional form (Ho et al., 2020). One simple way to expedite
the sampling process is to use strided steps (Nichol and Dhari-
wal, 2021), but this may compromise the quality of the samples.
Recently, Zheng et al. (2022) proposed a Truncated Diffusion
Probabilistic Model (TDPM) to shorten the diffusion process by
truncating the diffusion chain, which achieved a similar level of
performance as DDPM while achieving a significant speedup.

In this paper, inspired by TDPM, we propose a Flow-based
Truncated Denoising Diffusion Model (FTDDM) for super-
resolution MRSI. This model shortens the diffusion process
of DDPM by truncating the diffusion chain, and the truncated
steps are estimated using a normalizing flow-based network,
In contrast to the TDPM, which uses
as depicted in Fig. 1.

Siyuan Dong et al. / Medical Image Analysis (2024)

3

tion 2.2, followed by how mutli-scale super-resolution is incor-
porated into the network in Section 2.3. Section 2.4 describes
the design and training of the flow-based model for generat-
ing noisy images at the truncation point from Gaussian noise.
Finally, the overall algorithm to sample from FTDDM is sum-
marized in Section 2.5.

2.1. Dataset

3D high-resolution 1H-MRSI, T1-weighted (MP2RAGE)
and Fluid Attenuated Inversion Recovery (FLAIR) scans from
25 high-grade glioma patients were acquired on a 7T whole
body MRI (Magnetom, Siemens Healthcare) equipped with
a 32-channel receive coil array (Nova Medical).
IRB ap-
proval and informed consent from all participants were ob-
tained. MRSI sequence used spatial-spectral encoding to ac-
quire 3D metabolic maps with a 64×64×39 measurement ma-
trix and 3.4×3.4×3.4 mm³ nominal resolution in 15 minutes
(Hangel et al., 2020; Hingerl et al., 2020; Dong et al., 2021).
This resolution is notably high for MRSI due to the low SNR
of metabolite signals. Additional parameters included an acqui-
sition delay of 1.3 ms, a repetition time (TR) of 450 ms and a
spectral bandwidth of 2778 Hz.

T1 and FLAIR MRIs were skull-stripped and co-registered
to MRSI using FSL v5.0 (Smith et al., 2004). The pro-
cessed MRSI spectra, as described in Hangel et al. (2020);
Hingerl et al. (2020), were quantified using LCModel v6.3-
1 (Provencher, 2014) to obtain 3D metabolic maps. For each
of these maps, voxels with insufficient quality (SNR < 2.5, or
FWHM > 0.15 ppm due to B0 field inhomogeneity, or with
severe extracranial lipid contamination proximal to the skull)
were filtered out using a quality-filtering mask. In this work,
we focus on 7 metabolites considered as major markers of onco-
metabolism and proliferation (Hangel et al., 2020): total crea-
tine (tCr), total choline (tCho), N-acetylaspartate (NAA), gluta-
mate (Glu), inositol (Ins), glutamine (Gln), and glycine (Gly).

From each 3D MRSI scan of the 25 patients, we selected
9∼18 axial slices with clear spatial characteristics of brain.
Each slice provided 7 metabolites, resulting in a total of 2275
2D metabolic maps. These 64×64 metabolic maps are regarded
as high-resolution ground truth, from which we derived low-
resolution images using k-space truncation. The size of the
truncation window depends on the upscaling factor, which will
be discussed later.

2.2. Truncated Denoising Diffusion

The conventional diffusion model, DDPM (Ho et al., 2020),
adopts a forward and a reverse diffusion process to establish a
mapping between a target distribution and a simple Gaussian
distribution, as illustrated in Fig.1(a). Starting with a high-
resolution metabolic map x0 ∼ q (x0), the forward diffusion
process gradually adds Gaussian noise to x0 over T diffusion
steps until a pure Gaussian noise xT is achieved

q (x1:T | x0) =

T(cid:89)

q (xt | xt−1) ,

t=1
(cid:16)
q (xt | xt−1) = N

(cid:112)

(cid:17)
1 − βtxt−1, βtI

xt |

(1)

Fig. 1. A comparison between (a) the conventional diffusion model DDPM
and (b) our method FTDDM. x0 is the noiseless high-resolution MRSI
metabolic map. The forward diffusion process gradually adds Gaussian
noise to x0. The noise is only added to the region of interest, as defined by
a quality-filtering mask, to avoid the necessity of suppressing noise from
the background during the reverse diffusion process. The reverse diffusion
process uses a denoising network with parameters θ to retrace the forward
diffusion process, provided with any condition images y. F−1
ϕ is the inverse
of a normalizing flow-based network used to bridge the gap between the
pure Gaussian noise z and the noisy image at the truncation point xTtrunc .

an adversarial network, our approach leverages a normalizing
flow-based network to bridge the gap between pure Gaussian
noise and the noisy image at the truncation point. This is be-
cause flow-based networks were trained with likelihood max-
imization, which is more stable than adversarial training, and
demonstrated superior performance over GAN in the recent
In addi-
MRSI super-resolution work (Dong et al., 2022c).
tion, we condition our network on the upscaling factor using
Conditional Instance Normalization. This promotes multi-scale
super-resolution, eliminating the need to train a separate net-
work for each upscaling factor. Moreover, we incorporate a
temperature parameter to flexibly adjust the sharpness of the
output images and investigate the trade-off between image vi-
sual quality and fidelity. To train and evaluate the proposed
method, we develop a 1H-MRSI dataset acquired from 25 high-
grade glioma patients. Experimental results show that FTDDM
outperforms existing generative models, i.e. GAN and flow,
while accelerating the sampling process by over 9-fold rela-
tive to DDPM. Neuroradiologists were invited to evaluate our
method from a range of clinical perspectives, which confirms
the clinical advantages of our super-resolved MRSI.

Our most significant contributions are: (1) development of a
novel Flow-based Truncated Denoising Diffusion Model (FT-
DDM) for performant and sampling-efficient super-resolution
MRSI; (2) adoption of network conditioning to facilitate multi-
scale super-resolution; (3) introduction of a temperature param-
eter for sharpness adjustment; (4) development of an in vivo 1H-
MRSI dataset acquired from glioma patients for training deep
learning networks; and (5) Integration of neuroradiologists’ rat-
ings to assess the quality of super-resolution metabolic maps
relative to the ground truth from clinical perspectives.

2. Material and methods

We first describe the acquisition and pre-processing of our
dataset in Section 2.1. We then present our Truncated Denois-
ing Diffusion model and the corresponding loss function in Sec-

TruncatedDenoisingDiffusionFlow-basedNoisyImageGeneration(b)Flow-basedTruncatedDenoisingDiffusionModel(Ours)(a)ConventionalDiffusionModel(DDPM)ForwardDiffusionq(x!|x!"#)x$ReverseDiffusion&%(x!"#|x!,y)x$x&!"#$%)~+(,',-').∅"#(),y)ForwardDiffusionq(x!|x!"#)ReverseDiffusion&%(x!"#|x!,y)x&~+(0,0)4

Siyuan Dong et al. / Medical Image Analysis (2024)

Fig. 2. Overview of the proposed method. The truncated denoising diffusion employs a Denoising UNet to iteratively estimate and remove noise from
xTtrunc , resulting in a noiseless high-resolution MRSI metabolic map x0. The Denoising UNet also takes the condition y, which is a concatenation of the
low-resolution (LR) metabolic map, a quality-filtering mask M, T1 MRI and FLAIR MRI, i.e. y = {LR, M, T1, FLAIR}. The Denoising UNet consists of
Residual Network (ResNet) blocks and Conditional Instance Normalization (CIN). The CIN embeds timestep t and upscaling factor s into the network.
The blocks in the middle have multi-head attention (Attn) modules, following Nichol and Dhariwal (2021). xTtrunc is generated from the Gaussian noise z
via the flow-based noisy image generation network, which comprises a series of flow layers across multiple dimensions, in line with Dong et al. (2022c).
Each flow layer contains conditional affine coupling, affine injector, invertible 1 × 1 convolution and activation normalization (Lugmayr et al., 2020). The
condition images y are infused into the flow layers through Condition Networks (Condition Net), which consist of convolution layers and LeakyReLU.

where βt ∈ (0, 1) is the predefined noise variance at each
timestep t. Based on the property of Gaussian distribution, we
can obtain an analytical form of the forward process for an ar-
bitrary timestep t

q (xt | x0) = N (cid:0)xt |

√

γtx0, (1 − γt)I(cid:1)

(2)

where γt = (cid:81)T
i=1(1 − βi). The reverse diffusion process coun-
teracts the forward diffusion process by gradually eliminating
noise from xT ∼ N(0, I) to ultimately approximate x0, given
any condition image y

pθ (x0:T −1 | xT , y) = p (xT )

pθ (xt−1 | xt, y) = N

(cid:16)

xt−1 | µθ (y, xt, t) , σ2
t I

(3)

(cid:17)

,

T(cid:89)

t=1

pθ (xt−1 | xt, y)

= 1−γt−1
1−γt

where the mean µθ (y, xt, t) is learnt with a Denoising UNet with
model parameters θ (Ho et al., 2020), and the variance is fixed
to σ2
βt as suggested by Peng et al. (2022). This re-
t
verse process can be regarded as a Markov chain with learned
Gaussian transitions with an initial state of p(xT ) = N(0, I).
However, to approximate the reverse process with this network
parameterized Gaussian distribution, the value of βt must be
sufficiently constrained to ensure that the forward and reverse
processes have approximately the same functional form (Sohl-
Dickstein et al., 2015; Ho et al., 2020). As a result, T should be
selected large enough (typically thousands of diffusion steps)

to make p (xT ) virtually identical to standard Gaussian noise
N(0, I). This requirement makes the reverse diffusion process,
or the sampling process, extremely slow due to the thousands of
network evaluations. To overcome this issue, taking inspiration
from Zheng et al. (2022), we shorten the sampling process by
truncating the diffusion chain at Ttrunc and initiating the reverse
denoising from a noisy image xTtrunc rather than pure Gaussian
noise, as depicted in Fig.1(b). The truncated denoising diffu-
sion process is now characterized as

(cid:0)x0:Ttrunc−1 | xTtrunc, y(cid:1) = p (cid:0)xTtrunc

(cid:1)

pθ

Ttrunc(cid:89)

t=1

pθ (xt−1 | xt, y)

(4)

the truncation point
The distribution of noisy images at
(cid:1) is estimated from Gaussian noise using a normaliz-
p (cid:0)xTtrunc
ing flow-based network, which will be detailed in Section 2.4.
To fulfill Equation 4, a Denoising UNet ϵθ with parameters θ is
trained to estimate the noise ϵ in xt at a given timestep t

E(x0,y)Eϵ,t,s ∥ϵ − ϵθ (y, xt, t, s)∥2
2

(5)
where xt = √
γtx0 + (1 − γt)ϵ and ϵ ∼ N(0, I) based on Equation
2. Timestep t is uniformly sampled from U(1, Ttrunc). s rep-
resents the upscaling factor, which will be detailed in Section
2.3.

The detailed architecture of the Denoising UNet is shown in
Fig.2, adhering to the design presented by Nichol and Dhari-
wal (2021). Specifically, x0 is a single noiseless high-resolution

DenoisingUNetFlow-basedNoisyImageGenerationNetwork!~#(%!,'!))"!"#$%TruncatedDenoisingDiffusionNoisyImageGeneration)#)#$%)&)"!"#$%(",$)DenoisingUNet)#y)#$%(",$)ResNet+CINResNet+CIN+AttnFlow-basedNoisyImageGenerationNetworkConditionNetFlowFlowFlowExpand…Merge……)"!"#$%!yyLR+T1FLAIR……copySiyuan Dong et al. / Medical Image Analysis (2024)

MRSI metabolic map. The condition y is a concatenation of
four components: low-resolution (LR) metabolic map, quality-
filtering mask M, T1 MRI and FLAIR MRI, i.e. y = {LR,
M, T1, FLAIR}. The inclusion of the quality-filtering mask
enables the network to differentiate between artificial features
(voxels with zero intensity) generated by quality filtering and
genuine metabolic characteristics. T1 and FLAIR MRIs may
offer high-resolution anatomical information beneficial for the
super-resolution process (Dong et al., 2021).

2.3. Multi-scale Super-resolution

Upscaling factor is defined as the factor that resolution is
improved on each dimension. For example, improving an im-
age’s resolution from 16×16 to 64×64 gives an upscaling fac-
tor of 4. Depending on the acquisition protocol and the spe-
cific MRSI application, experimentally acquired resolutions can
vary. Therefore, the upscaling factor often remains unknown
prior to training the super-resolution network (Dong et al.,
2022b). Most of the previous MRSI super-resolution networks
were designed single-scale (Iqbal et al., 2019; Dong et al., 2021,
2022c), which requires training an independent network for
each upscaling factor. This is time-consuming and memory-
inefficient. To enable multi-scale super-resolution, we condi-
tion the Denoising UNet with the upscaling factor by injecting
s to the network. Specifically, the feature maps after the convo-
lution layers in the residual blocks are modulated with Condi-
tional Instance Normalization (Huang and Belongie, 2017)

f ′ = ˆσ(t, s)(

f − µ( f )
σ( f )

) + ˆµ(t, s)

(6)

where µ( f ) ∈ RC and σ( f ) ∈ RC are the channel-wise mean and
standard deviation of the feature map f with channel number
C. The modulated mean ˆµ and standard deviation ˆσ are learned
from t and s using a multilayer perceptron (4 fully-connected
layers with Sigmoid Linear Units (Elfwing et al., 2018), or
SiLUs, activation functions in between). This approach ensures
the network uniquely addresses each upscaling factor.

2.4. Flow-based Noisy Image Generation

Normalizing flow constructs an unknown target distribution
from a simple base distribution using a flow of invertible trans-
formations (Rezende and Mohamed, 2015). Given that xTtrunc
represents a sample from the distribution of noisy images at the
truncation point and y is the corresponding set of condition im-
ages, we use an invertible neural network Fϕ to transform xTtrunc
into a latent Gaussian variable z, i.e. z = Fϕ(xTtrunc, y). Once
this transformation is learned, the network can generate sam-
(cid:1) by sampling z from
ples from the target distribution p (cid:0)xTtrunc
its distribution pz(z) and inversely passing through the network
ϕ (z, y). Based on the change of variable formula, the
xTtrunc
target distribution can be expressed as

= F−1

pxTtrunc |y(xTtrunc|y) = pz(z)

(cid:12)(cid:12)(cid:12)(cid:12)(cid:12)(cid:12)

det

(cid:32) ∂Fϕ(xTtrunc, y)
∂xTtrunc

(cid:33)(cid:12)(cid:12)(cid:12)(cid:12)(cid:12)(cid:12)

(7)

with ∂Fϕ
∂x being the Jacobian matrix (Winkler et al., 2019). This
expression can be reformulated into a negative log-likelihood
(NLL) loss for network training

5

(8)

LNLL = −log pz(z) − log

det

(cid:12)(cid:12)(cid:12)(cid:12)(cid:12)(cid:12)
(cid:13)(cid:13)(cid:13)(cid:13)

(cid:33)(cid:12)(cid:12)(cid:12)(cid:12)(cid:12)(cid:12)
(cid:32) ∂(Fϕ(xTtrunc, y)
∂xTtrunc
+ (cid:13)(cid:13)(cid:13)log(2πσz

2

(cid:13)(cid:13)(cid:13)(cid:13)

(cid:13)(cid:13)(cid:13)1) be-
where the first term equals − 1
2)
2 (
cause z follows a Gaussian distribution with learned mean µz
and standard deviation σz, i.e. z ∼ N(µz, σz).

z−µz
σz

2

Observing that the noisy image xTtrunc should center around
x0, we add a guide loss in the sampling direction. This encour-
ages the network to generate an estimated noisy image ˆxTtrunc
that centers around x0 (Liang et al., 2021; Dong et al., 2022c).
The guide loss is composed of two fidelity-oriented loss func-
tions, pixel loss and structural loss:

Lguide = (1 − α)Lpixel(x0, ˆxτ f =0

Ttrunc

) + αLstructural(x0, ˆxτ f =0

Ttrunc

).

(9)

Lpixel is the pixel-wise L1-distance between two images, and
Lstructural measures the Multiscale Structural Similarity (MSS-
SIM) between two images (Dong et al., 2021; Wang et al.,
2003). The scalar α ∈ (0, 1) defines the weight between the
two losses. τ f ∈ (0, 1) acts as a temperature parameter that
ϕ (z, y) with
controls the variance of the sample:
z ∼ N(µz, τ f σz). In the guide loss, we set τ f = 0 to encourage
that the center of the distribution of ˆxTtrunc locates around x0.

ˆxτ f
Ttrunc

= F−1

The overall loss for the flow-based noisy image generation
network is a weighted combination of the NLL loss (Equation
8) and the guide loss (Equation 9)

L f low = LNLL + λLguide

(10)

2.5. Sampling from FTDDM

To generate noisy images at the truncation point, we use the

trained flow-based noisy image generation network Fϕ:

ˆxTtrunc

= F−1

ϕ (z, y),

z ∼ N(µz, τ f σz).

(11)

To generate clean high-resolution MRSI images x0 from the
estimated xTtrunc through the reverse diffusion process, we use
the trained Denoising UNet ϵθ and apply the sampling formula
derived in the original DDPM paper (Ho et al., 2020) iteratively:

xt−1 =



xt −

1
1 − βt

(cid:112)

βt
1 − γt

(cid:112)

ϵθ (y, xt, t, s)





+ σtzt

(12)

where t = Ttrunc, . . . , 1, and zt is a latent Gaussian variable
for the diffusion model at timestep t. Observing that the vi-
sual sharpness of the generated images is correlated to the vari-
ance of the latent Gaussian variable in the flow-based networks
(Dong et al., 2022c; Lugmayr et al., 2020), we analogously in-
troduce a temperature parameter τd ∈ (0, 1) into our diffusion
model, such that zt ∼ N(0, τdI). In this way, the sharpness of
the generated images can be flexibly adjusted by τd. The overall
sampling process of FTDDM is described in Algorithm 1.

6

Siyuan Dong et al. / Medical Image Analysis (2024)

Algorithm 1 Sampling from FTDDM

3.2. Experimental Studies

1: z ∼ N(µz, τ f σz)
= F−1
2: ˆxTtrunc
ϕ (z, y)
= ˆxTtrunc
3: xTtrunc
4: for t = Ttrunc, . . . , 1 do
5:

zt ∼ N(0, τdI) if t > 1, else zt = 0
(cid:32)
xt − βt√
xt−1 =

(cid:33)
ϵθ (y, xt, t, s)

1√

1−βt

1−γt

+ σtzt

6:

7: end for
8: return x0

3. Experiments and Results

3.1. Implementation Details

We implemented 5-fold cross-validation on our dataset com-
prising 25 patients. In each fold, 15 patients were used for train-
ing, 5 for validation and another 5 for testing. Across these
folds, the average counts of 2D metabolic maps used for train-
ing, validation and testing are 1365, 455 and 455, respectively.
The training dataset was substantially augmented using random
rotation, flipping and translation during training. The validation
dataset was used to monitor convergence and save the model
with the lowest validation loss. The low resolutions were uni-
formly sampled during training from 13 values: LR ∈ {8×8,
10×10, 12×12, ..., 30×30, 32×32}, which corresponds to up-
scaling factors of s ∈ {8.0, 6.4, 5.3, ..., 2.1, 2.0}. T1 and FLAIR
images were down-sampled to a consistent resolution of 64×64
with the high-resolution metabolic maps and were normalized
between [0, 1] before being input to the network.

The Denoising UNet, shown in Fig.2 follows the same archi-
tecture as proposed in Nichol and Dhariwal (2021). It has four
stages of downsampling and four stages of upsampling, each
with three convolutional residual blocks. The number of chan-
nels used at each stage is 64, 128, 192 and 256, respectively.
The upscaling factor s and sinusoidal embedding of timestep
t are passed to the residual blocks via Conditional Instance
Normalization. Multi-head attention blocks with four attention
heads are used between the residual blocks at 16×16 and 8×8
feature map resolution levels.

The diffusion models employed a total of T =1000 diffusion
steps, as recommended by Ho et al. (2020). Our FTDDM trun-
cated the diffusion chain at Ttrunc=100, equivalent to roughly
10-fold acceleration. βt follows a cosine noise schedule as pro-
posed by Nichol and Dhariwal (2021). The temperature pa-
rameters for sampling from the diffusion model and the flow-
based network were set to τd=0.9 and τ f =0.9, respectively.
The weighting parameters for the loss function are α=0.84
(Zhao et al., 2016) and λ=10 (Dong et al., 2022c). The pro-
posed model was trained with Adam optimizer (Kingma and
Ba, 2014), 100,000 iterations and batch size of 8. The initial
learning rate was set to 1×10−4, followed by a decay per iter-
ation. The methods for comparison were implemented based
on their original publications and also trained in a multi-scale
manner. All models were implemented with PyTorch and run
on NVIDIA GTX 1080 and V100 GPUs.

We conducted both quantitative and qualitative comparisons
of our proposed method, FTDDM, against other state-of-the-
art deep learning models. MUNet-FS-cWGAN (Dong et al.,
2022b) is a Multi-encoder UNet (MUNet) architecture trained
with conditional Wasserstein GAN (cWGAN). It uses a Filter-
Scaling (FS) strategy for multi-scale super-resolution. The
Flow Enhancer (Dong et al., 2022c) is a normalizing flow-based
invertible network designed to enhance the visual quality of
the blurry super-resolution images given by MUNet. DDPM
(Ho et al., 2020) is the conventional diffusion model that uses
the full diffusion chain T =1000 to iteratively transform Gaus-
sian noise into high-resolution MRSI images (Fig.1(a)), given
the condition images y. As a baseline method to reduce sam-
pling time, we implemented the simple striding, or respacing,
method to reduce DDPM sampling steps from T = 1000 to
Trespace=100 by evenly skipping the diffusion steps (Nichol and
Dhariwal, 2021). DPM-Solver++ is a high-order ODE solver
designed to generate high-quality samples from diffusion mod-
els within a small number of steps (Lu et al., 2022), which we
have implemented for DDPM. Furthermore, we implemented
TDPM (Zheng et al., 2022) which uses a truncated diffusion
chain and adopts a GAN to estimate the noisy images at the
truncation point. For quantitative analyses, we evaluated the
super-resolution performance using three metrics, Normalized
Root Mean Square Error (NRMSE), Peak Signal-to-Noise Ra-
tio (PSNR) and Structural Similarity Index (SSIM). Sampling
efficiency was measured by the number of function evaluations
(NFE) (Zheng et al., 2022).

Our FTDDM consists of two components: a diffusion model
(Truncated Denoising Diffusion) and a normalizing flow model
(Flow-based Noisy Image Generation). We conducted abla-
tion studies to showcase the significance of each component.
Key design elements, including the guide loss Lguide and the
uses of quality-filtering mask M and MRIs as condition im-
ages, were also justified through ablation studies. We studied
the selection for Ttrunc, testing the performance of FTDDM at
values of Ttrunc=20, 50 and 100. We also attempted to combine
DPM-Solver++ with FTDDM to further reduce the number of
sampling steps, observing that the remaining sampling steps in
the Truncated Denoising Diffusion model can be resolved us-
ing DPM-Solver++. Moreover, to confirm that conditioning on
the upscaling factor using Equation 6 aids the network in pro-
cessing each low resolution at the right scale, we studied the
network performance across different combinations of actual
and conditioned upscaling factors. Furthermore, effect of the
temperature parameter τd on the image sharpness was investi-
gated. The image sharpness, or visual quality, was evaluated
quantitatively using Learned Perceptual Image Patch Similarity
(LPIPS), which measures the high-level similarity between two
images using a pretrained VGG network and aligns closely with
human perceptual judgment (Zhang et al., 2018).

To confirm the clinical advantage of our method, we invited
2 experienced neuroradiologists to assess the quality of our
super-resolution images relative to ground truth from clinical
perspectives. Radiologists’ rating was considered as a key eval-
uation criterion in previous deep learning-based image recon-

Siyuan Dong et al. / Medical Image Analysis (2024)

7

Table 1. Quantitative comparisons of FTDDM against other deep learning methods at three upscaling factors s=8.0, 4.0, 2.0. NFE: number of function
evaluations, Time: Sampling time in seconds (s) for a single image slice, Params: number of model parameters in millions (M), NRMSE: Normalized Root
Mean Square Error, PSNR: Peak Signal-to-Noise Ratio, SSIM: Structural Similarity Index.

s=8.0 (LR=8×8)

s=4.0 (LR=16×16)

s=2.0 (LR=32×32)

Methods

MUNet-FS-cWGAN
Flow Enhancer
DDPM (T =1000)
DDPM (Trespace=100)
DPM-Solver++ (T solver=100)
TDPM (Ttrunc=100)
FTDDM (Ttrunc=100)

NFE

1
1
1000
100
101
101
101

Time
(s)
0.05
0.22
12.44
1.25
1.46
1.27
1.33

Params
(M)
27.5
37.6
30.3
30.3
30.3
60.6
50.5

NRMSE↓

PSNR↑

SSIM↑

NRMSE↓

PSNR↑

SSIM↑

NRMSE↓

PSNR↑

SSIM↑

0.414±0.188 26.0±2.3 0.864±0.043
0.380±0.193 26.9±2.4 0.882±0.038
0.364±0.174 27.2±2.5 0.884±0.036
0.395±0.183 26.4±2.3 0.868±0.040
0.413±0.183 26.0±2.5 0.864±0.041
0.382±0.169 26.6±2.6 0.876±0.038
0.356±0.168 27.3±2.5 0.888±0.036

0.344±0.164 27.7±2.5 0.904±0.036
0.321±0.175 28.5±2.5 0.917±0.031
0.287±0.136 29.3±2.9 0.927±0.027
0.317±0.145 28.3±2.6 0.911±0.031
0.325±0.147 28.1±2.9 0.911±0.032
0.290±0.138 29.2±3.0 0.927±0.028
0.276±0.134 29.6±2.9 0.932±0.027

0.238±0.110 30.9±2.8 0.956±0.019
0.240±0.140 31.1±2.7 0.956±0.020
0.183±0.086 33.2±3.4 0.970±0.014
0.212±0.096 31.9±2.9 0.958±0.018
0.208±0.094 32.1±3.4 0.962±0.017
0.175±0.082 33.6±3.7 0.972±0.014
0.170±0.080 33.9±3.6 0.974±0.013

struction tasks (Muckley et al., 2021; Dong et al., 2022a; Zhou
et al., 2022). To determine the lowest resolution the network
can effectively manage, or the “breakpoint” of our method, we
asked the neuroradiologists to evaluate the model performance
at three extremely low input resolutions of 6×6, 4×4 and 2×2.

3.3. Results and Discussion
3.3.1. Quantitative evaluations

Table 1 presents the quantitative comparison of the proposed
FTDDM against other deep learning models at three different
upscaling factors s=8.0, 4.0 and 2.0. Compared to the GAN-
based model (MUNet-FS-cWGAN) and the flow-based model
(Flow Enhancer), the diffusion model DDPM excels across all
metrics. This highlights the superior learning capability of the
diffusion model within this set of generative models. How-
ever, DDPM requires 1000 NFE during sampling, translating
to a sampling time of approximately 12.44 seconds for a single
image slice on our devices. Reducing the NFE to 100 with the
simple respacing method (Trespace=100) downgrades the per-
formance, as skipping the diffusion steps yields images that
are less denoised. Using the same number of sampling steps,
DPM-Solver++ with T solver=100 fails to perform better than
the respacing method. However, we show in Section 3.3.4 that
DPM-Solver++ can outperform the respacing method when
fewer sampling steps are used. The truncation method TDPM at
Ttrunc=100 outperforms the respacing method and offers com-
parable performance with the DDPM at T =1000. TDPM re-
quires 101 NFE, due to an extra GAN function evaluation. Our
proposed method, FTDDM, achieves even better performance
than TDPM, indicating the flow-based network’s superiority
over GAN in generating noisy images at the truncation point.
For a single image slice, FTDDM at Ttrunc=100 has a sampling
time of approximately 1.33 seconds, which is over 9-fold accel-
eration relative to DDPM. Since evaluating the flow-based net-
work for generating noisy images at the truncation point takes
extra time (one additional NFE), the speed increase is slightly
below 10-fold. Wilcoxon signed-rank tests were conducted be-
tween each pair of scores for all methods in Table 1, for which
the results indicate that all differences are significant with P val-
ues < 0.001.

3.3.2. Qualitative evaluations

The quantitative improvement given by FTDDM is reflected
by the better image quality and tumor visualization in quali-
tative analysis. The qualitative results of different methods at

two different upscaling factors s=4.0 and s=8.0 are displayed
in Fig.3 and Fig.4, respectively. The low-resolution images
are interpolated to the same resolution as the high-resolution
images (64×64) by filling the high-frequency components of
the k-space with zeros, i.e. zero-filled images. Compared to
the ground truth high-resolution images, the zero-filled low-
resolution images appear blurry and lack high-frequency im-
age details. While MUNet-FS-cWGAN and Flow Enhancer can
recover a large portion of high-frequency features, they either
fail to capture the tumor contrast (tCr map from Fig.3) or dis-
tort the tumor shape (Gly map from Fig.3 and both maps from
Fig.4) when compared to the ground truth. DDPM has greater
learning capability and reconstructs the tumors more consistent
with the ground truth. Additionally, images given by DDPM
more accurately capture the characteristics of white matter and
gray matter. TDPM, due to its GAN dependence, can exhibit
training instability and occasionally introduce pronounced arti-
facts, as observed in the tCh map from Fig.4. Among the diffu-
sion models, FTDDM reconstructs tumor characteristics clos-
est to ground truth and yields the lowest overall error. The error
maps of FTDDM exhibit less bright spots compared to the other
methods. The uncertainty map (framed in red) for FTDDM was
calculated from the standard deviation of 50 repeated samples
and acts as a tool for error estimation. Typically, uncertainty
is more pronounced around the brain’s periphery, suggesting
the model detected a higher variance in these areas. This ob-
servation aligns with De Graaf (2019) and Ziegs et al. (2023),
which mentions the stronger signal distortion due to extracra-
nial lipid contamination and B0 field inhomogeneity proximal
to the skull.

3.3.3. Ablation studies

Table 2 shows the ablation studies on the diffusion model
and the normalizing flow model in FTDDM at an upscaling
factor of s=4.0. FTDDM is equivalent to a normalizing flow
model when the truncation point is selected as Ttrunc=0 and is
equivalent to a diffusion model when Ttrunc=1000. Using the
flow model alone underperforms the combined model by a large
margin due to the missing diffusion process. Conversely, using
the diffusion model alone requires a large number of sampling
steps while still underperforming the combined model. Abla-
tion studies on specific design elements at an upscaling factor
of s=8.0 are presented in Table 3. Omitting the quality-filtering
mask from the condition images makes the model interpret ar-
tificial features introduced by quality filtering as genuine image

8

Siyuan Dong et al. / Medical Image Analysis (2024)

Fig. 3. Qualitative comparisons of FTDDM against other methods at upscaling factor s=4.0. The two examples are: a tCr image from patient p1 and a Gly
image from patient p2. FLAIR MRI provides the corresponding anatomical reference, with the tumor delineated by the red dashed line. Each metabolic
map is shown alongside with its error map, except for ground truth. Note that the images below ground truth, framed in red, are the standard deviation
maps of 50 FTDDM samples and can be used for uncertainty estimation (they are not error maps of ground truth).

Fig. 4. Qualitative comparisons of FTDDM against other methods at upscaling factor s=8.0. The two examples are: a tCh image from patient p3 and a Glu
image from patient p4.

features, resulting in a significant deterioration in model perfor-
mance. Surprisingly, the removal of T1 and FLAIR MRIs only
marginally affects the performance, which suggests that the cor-
relation between MRIs and MRSI is somewhat trivial for our in
vivo dataset. The network does not seem to integrate substan-
tial anatomical information from MRIs into the super-resolution
MRSI. This implies that the traditional super-resolution MRSI
methods that rely heavily on MRI-based regularization (Jain

et al., 2017; Lam and Liang, 2014; Kasten et al., 2016) might
fail on in vivo MRSI dataset. Lastly, the guidance loss helps to
boost the model performance. Wilcoxon signed-rank tests indi-
cate that all differences in Table 2 and Table 3 are statistically
significant with P values < 0.001.

FLAIRZero-filledMUNet-FS-cWGANFlowEnhancerDDPM(T=1000)TDPM(Ttrunc=100)FTDDM(Ttrunc=100)GroundTruthp1,tCrErrorMapp2,GlyErrorMap𝒔=4.0FLAIRZero-filledMUNet-FS-cWGANFlowEnhancerDDPM(T=1000)TDPM(Ttrunc=100)FTDDM(Ttrunc=100)GroundTruthp3,tChErrorMapp4,GluErrorMap𝒔=8.0Siyuan Dong et al. / Medical Image Analysis (2024)

9

Table 4. Study of combining DPM-Solver++ with FTDDM to further re-
duce the number of sampling steps. SSIM scores are shown for each valid
combination of Ttrunc in FTDDM and T solver in DPM-Solver++.

Ttrunc=100
Ttrunc=50
Ttrunc=20

no DPM-solver++
0.932±0.027
0.929±0.027
0.919±0.029

T solver=50
T solver=10
T solver=20
0.928±0.028 0.928±0.028 0.927±0.028
0.922±0.029 0.922±0.029
0.912±0.031

-

-

-

DDM impacts the model performance, as shown in Table 4.
When Ttrunc=100, the number of sampling steps (or NFE) can
be further reduced to 50, 20 or 10 by using DPM-Solver++ at
T solver=50, 20 or 10. When Ttrunc=50, the number of sampling
steps can be further reduced to 20 or 10 by using T solver=20
or 10. For Ttrunc=20, it can be reduced to 10. It can be ob-
served that introducing DPM-Solver++ always slightly wors-
ens the performance compared to using FTDDM alone. How-
ever, achieving further reduction in sampling steps with fewer
T solver only marginally hurts the performance, better than us-
ing DPM-Solver++ alone as shown in Fig.5. Before applying
DPM-Solver++ for further reduction, a larger Ttrunc, such as
100, is recommended to ensure a higher upper limit of the per-
formance.

3.3.6. Justification of network conditioning

We subsequently studied the model performance under var-
ious combinations of actual upscaling factors and conditioned
upscaling factors, as shown in Fig.6. The model performance,
measured with SSIM, consistently reaches its optimum when
the conditioned upscaling factor matches with the actual upscal-
ing factor. This indicates that leveraging Conditional Instance
Normalization to modulate the Denoising UNet empowers the
network to super-resolve different low resolutions at their ap-
propriate scales.

Table 2. Ablation studies on the diffusion model and the normalizing flow
model in FTDDM.

Method
Flow only (Ttrunc=0)
Diffusion only (Ttrunc=1000)
Diffusion + Flow (Ttrunc=100)

NRMSE↓
0.320±0.155
0.282±0.134
0.276±0.134

PSNR↑
28.3±2.3
29.4±2.9
29.6±2.9

SSIM↑
0.910±0.030
0.929±0.027
0.932±0.027

Mask MRI

Table 3. Ablation studies on design elements. ✓ or × indicates whether a
certain design element is included or not.
NRMSE↓
0.419±0.221
0.361±0.170
0.358±0.169
0.356±0.168

SSIM↑
0.866±0.047
0.885±0.036
0.884±0.035
0.888±0.036

PSNR↑
25.9±2.7
27.2±2.5
27.3±2.4
27.3±2.5

Lguide
✓

×
✓

×
✓

×
✓

✓

✓

✓

✓

✓

3.3.4. Selection of Ttrunc

We studied the performance of different models across vari-
ous sampling steps, specifically, 100, 50 and 20 (Fig.5). Com-
pared to the unaccelerated DDPM (the cyan line), the respacing
method (the blue line) significantly degrades the performance
as fewer sampling steps are used (Trespace=50 and Trespace=20).
Using the ODE solver DPM-Solver++, the rate of this degrada-
tion is considerably slower. The truncation method TDPM out-
performs DPM-Solver++, and our FTDDM achieves the best
performance among these acceleration methods. At around
Ttrunc=50, FTDDM achieves a similar level of performance
as the unaccelerated DDPM, which is equivalent to an ap-
proximately of 20-fold acceleration. Therefore, although we
used Ttrunc=100 throughout this paper to pursue a better per-
formance, our model can certainly be operated at Ttrunc=50 to
attain greater acceleration. At Ttrunc >50, our FTDDM is able
to outperform DDPM because the Denoising UNet can focus on
denoising a less noisy image xTtrunc, which is easier to learn than
denoising a pure Gaussian noise image z as in DDPM. This is
consistent with the observation that less training iteration is re-
quired for the diffusion part to converge when Ttrunc is smaller
(Zheng et al., 2022).

3.3.5. Combining with DPM-Solver++

Observing that the remaining sampling steps in the Truncated
Denoising Diffusion model can be further reduced with DPM-
Solver++, we studied how combining DPM-Solver++ with FT-

Fig. 5. Model performance of DDPM, DDPM with respacing, DPM-
Solver++, TDPM and FTDDM at different numbers of sampling steps
(Trespace for DDPM respace, T solver for DPM-Solver++, Ttrunc for TDPM
and FTDDM).

Fig. 6. Model performance (measured in SSIM) under different combina-
tions of actual upscaling factors (horizontal axis) and conditioned upscal-
ing factors (color bars). For conciseness, only 5 adjacent values of condi-
tions are shown for each actual upscaling factor.

10

Siyuan Dong et al. / Medical Image Analysis (2024)

2 rated over 96% of the images as 90, across all evaluation met-
rics. This reveals a significant enhancement compared to the
low-resolution images. Fig.9 shows the low-resolution, super-
resolution and ground truth images of 7 metabolites from a slice
containing a lesion, which is an example of what was presented
to the neuroradiologists for image quality assessment. It is ob-
vious that the lesion is less conspicuous in the 8×8 zero-filled
low-resolution images, and FTDDM successfully reconstructed
the lesion contrast in tCr, tCho, Ins, Gln and Gly. This affirms
why all super-resolution images were scored 90 (excellent) for
lesion conspicuity. Moreover, the super-resolution images ex-
hibit clear contrast between white matter and gray matter. This
is especially observable in tCr, NAA and Glu maps, where con-
centrations are higher in gray matter. These metabolic char-
acteristics are consistent with the ground truth images and the
biological facts (Pouwels and Frahm, 1998).

3.3.9. Determining the lowest input resolution

Fig.10 presents neuroradiologists’ ratings for images at three
extremely low resolutions to determine the “breakpoint” of our
method. Low-resolution images at 2×2, 4×4 and 6×6 predomi-
nantly scored 10 across all metrics, indicating very poor quality.
Super-resolution results of the 6×6 images mostly reach scores
of 70 and 90, which is a significant enhancement. For 4×4, the
super-resolution images were scored 50 or 70, indicating bor-
derline acceptability. However, when it comes to 2×2, many
super-resolution images were scored 50 or below. Supple-
mentary Fig.S1 provides examples of these low-resolution and
super-resolution images, highlighting that super-resolution im-
ages of 2×2 do not align well with ground truth. Notably, tumor
contrast begins to emerge in the super-resolution images of 6×6.
As a result, our confidence in the super-resolution results is re-
tained only for the low-resolutions higher than 6×6×39 (equiva-
lent to approximately 36×36×3.4mm3); below this, our method
might fail. For future applications, to achieve good super-
resolution image quality, it is recommended that low-resolution
MRSI data is acquired at resolutions finer than 36×36×3.4mm3
(assuming similar acquisition techniques).

3.3.10. Clinical values
it

Lastly,

is worth noting that our 3D high-resolution
MRSI datasets were acquired on a 7T MRI scanner using
spatial-spectral encoding, which make it possible to acquire
3.4×3.4×3.4mm3 resolution data in only 15 minutes. Using a
standard phase encoding scheme on a clinical 3T MRI system
(TR=450 ms and ellipsoidal k-space encoding) would require
approximately 8 hours of scan time to achieve a similar reso-
lution, which is clinically unfeasible. The proposed FTDDM,
trained with our dataset, is able to transform lower resolution
and faster scans into high-resolution metabolic maps. For ex-
ample, an MRSI acquisition at 8×8×39 (or 27×27×3.4mm3)
can in theory be completed in approximately 2 minutes, which
is a significant reduction in scan time from the 15 minutes
requirement for a 64×64×39 (or 3.4×3.4×3.4mm3) scan us-
ing our acquisition protocol. This reduction in scan time el-
evates MRSI’s potential to be integrated in a routine clinical
neuroimaging protocol. Furthermore, this time reduction also

Fig. 7. Sharpness adjustment with τd. (a) Network performance in PSNR,
SSIM and LPIPS at various levels of τd. Lower LPIPS (↓) is better. (b)
Visual sharpness of a super-resolution Ins image at various τd compared
to ground truth (GT). The tumor is delineated by the red dashed line in
FLAIR.

3.3.7. Sharpness adjustability

Our method provides the capability to adjust image sharp-
ness within the same network. The visual sharpness of the
super-resolution images can be flexibly controlled by the tem-
perature parameter τd, which comes with a trade-off between
image visual quality and image fidelity. As shown in Fig.7(a),
using smaller values of τd gives higher fidelity (indicated by
higher PSNR and SSIM) but worse visual quality (indicated
by higher LPIPS scores). Conversely, a larger τd improves the
visual quality but downgrades the fidelity. Fig.7(b) shows the
corresponding images. Smaller τd values, such as 0.0 and 0.2,
produces blurry images with reduced tumor contrast compared
to the ground truth. Setting τd between 0.8 and 1.0 achieves
sharpness close to the ground truth. According to the curves
in Fig.7(a), increasing τd from 0.9 to 1.0 yields marginal en-
hancement in visual quality (LPIPS) but at a significant cost to
fidelity (PSNR and SSIM). Therefore, we adopted τd=0.9 for
the entirety of this work.

3.3.8. Image quality assessment from neuroradiologists

Fig.8 shows neuroradiologists’ ratings to demonstrate the
clinical benefits of the super-resolution images given by FT-
DDM. We presented 2 experienced neuroradiologists with pairs
of low-resolution and super-resolution images in a blind way
(not labeled) from 20 slices, evenly selected from 10 patients.
Each slice contains images of 7 metabolites, summing to a total
evaluation of 140 image pairs. These images spanned five up-
scaling factors, s=8.0, 6.4, 5.3, 4.6 and 4.0, for a thorough eval-
uation. Conspicuity of each metabolite (tCr, tCh, NAA, Glu,
Ins, Gln and Gly) was judged relative to the ground truth and
scored as: 10 (poor), 30 (bad), 50 (fair), 70 (good) and 90 (ex-
cellent) (Chow et al., 2016). Using all metabolites, an overall
sharpness and the overall conspicuities of gray matter, white
matter, ventricles and lesion were judged relative to the ground
truth and scored using the same scoring system. For the slices in
which ventricles or lesion were not detected by the neuroradi-
ologists, an “NA” was given. We observe that the scores for the
low-resolution images ranged between 10-70 for Neuroradiolo-
gist 1 and predominantly stood at 50 for Neuroradiologist 2. Af-
ter being super-resolved by FTDDM, Neuroradiologist 1 rated
over 87% of the images as 90 (excellent), and Neuroradiologist

(a)(b)𝜏!=0.0𝜏!=0.2𝜏!=0.4𝜏!=0.6𝜏!=0.8𝜏!=1.0GTFLAIRSiyuan Dong et al. / Medical Image Analysis (2024)

11

Fig. 8. Image quality assessment based on neuroradiologists’ ratings. Image quality of low-resolution (LR) images and super-resolution (SR) images given
by FTDDM was blind-reviewed by Neuroradiologist 1 and 2. The horizontal axis shows the evaluation metrics. Each colored bar denotes the count of
images that received a specific score for the corresponding metric. The scoring system is: NA (not applicable), 10 (poor), 30 (bad), 50 (fair), 70 (good) and
90 (excellent).

the sampling process of the diffusion model. The noisy im-
age at the truncation point is estimated directly from Gaussian
noise via a normalizing flow-based network. The diffusion net-
work is conditioned on the upscaling factor, facilitating multi-
scale super-resolution. Additionally, a temperature parameter
is incorporated into our diffusion model to allow sharpness ad-
justment. Experimental results on our self-developed in vivo
1H-MRSI dataset indicate that FTDDM outperforms other deep
learning models and achieves over 9-fold acceleration com-
pared to the conventional diffusion model without loss of im-
age quality. Neuroradiologists’ assessments confirm the excel-
lent image quality given by the proposed method from clinical
perspectives and assist in identifying the lowest operable reso-
lution. To the best of our knowledge, we are the first to develop
deep learning-based super-resolution models and conduct com-
prehensive evaluations on in vivo MRSI dataset. Future work
to improve the generalization and robustness of the proposed
method can involve the inclusion of more datasets acquired
from other MRI systems (Nassirpour et al., 2018; Dong et al.,
2024) and/or from patients with different tumor types. The pro-
posed model can also be extended to deuterium metabolic imag-
ing (DMI) (De Feyter et al., 2018; Dong et al., 2020).

Fig. 9. Visualization of low-resolution (zero-filled from 8×8), FTDDM
super-resolution and ground truth images of 7 metabolites from a slice
containing tumor. The first row shows T1 MRI, FLAIR MRI and an exam-
ple of quality-filtering mask for NAA. The tumor is delineated by the red
dashed line in FLAIR.

markedly decreases effects of motion, an important considera-
tion when performing MRSI in clinical populations.

4. Conclusion

CRediT authorship contribution statement

In this work, we introduce a novel Flow-based Truncated De-
noising Diffusion Model (FTDDM) for super-resolution MRSI.
Our method truncates the diffusion chain and hence accelerates

Siyuan Dong: Conceptualization, Methodology, Software,
Validation, Formal analysis, Investigation, Data curation, Visu-
alization, Writing - original draft. Zhuotong Cai: Conceptual-

12

Siyuan Dong et al. / Medical Image Analysis (2024)

Fig. 10. Image quality assessment for three extremely low resolutions 2×2, 4×4 and 6×6. Due to limited space, only a subset of most representative
evaluation metrics is displayed. For each metric shown on the horizontal axis, ratings for low-resolution (LR) images at 2×2, 4×4 and 6×6 (indicated by
the number in the parenthesis) and their corresponding super-resolution (SR) images are presented.

ization, Writing - review & editing. Gilbert Hangel: Data cu-
ration, Writing - review & editing. Wolfgang Bogner: Data cu-
ration. Georg Widhalm: Data curation. Yaqing Huang: Writ-
ing - review & editing. Qinghao Liang: Writing - review &
editing. Chenyu You: Writing - review & editing. Chathura
Kumaragamage: Writing - review & editing. Robert K. Ful-
bright: Validation. Amit Mahajan: Validation. Amin Kar-
basi: Writing - review & editing. John A. Onofrey: Conceptu-
alization, Writing - review & editing. Robin A. de Graaf: Con-
ceptualization, Validation, Writing - review & editing. James
S. Duncan: Conceptualization, Writing - review & editing, Su-
pervision, Funding acquisition.

Acknowledgments

This work is part of Siyuan Dong’s PhD research (Dong,
2024), supported by the National Institutes of Health under
R01EB025840, R01CA206180 and R01NS035193. The data
acquisition was supported by the Austrian Science Fund grants
KLI 646, P 30701 and P 34198.

Supplementary material

Supplementary material was prepared and provided as a sep-

arate file along with the manuscript.

Data availability

References

The code will be available online. Data will be made avail-

able on request.

Declaration of competing interest

The authors declare the following financial interests/personal
relationships which may be considered as potential competing
interests: James S. Duncan is one of the Editors-in-Chief for
Medical Image Analysis.

Declaration of Generative AI and AI-assisted technologies
in the writing process

During the preparation of this work the author(s) used GPT-4
from OpenAI in order to improve readability and language. Af-
ter using this tool/service, the author(s) reviewed and edited the
content as needed and take(s) full responsibility for the content
of the publication.

Ardizzone, L., Kruse, J., Rother, C., K¨othe, U., 2018. Analyzing inverse prob-
lems with invertible neural networks, in: International Conference on Learn-
ing Representations.

Bogner, W., Otazo, R., Henning, A., 2021. Accelerated mr spectroscopic imag-
ing—a review of current and emerging techniques. NMR in Biomedicine
34, e4314.

Chen, Z., Dong, S., Sun, S., Chen, X., Liu, Y., Chen, T., 2024a. Mri reconstruc-

tion based on generative models. US Patent App. 17/891,702.

Chen, Z., Dong, S., Sun, S., Chen, X., Liu, Y., Chen, T., 2024b. Systems and
methods for processing medical images with invertible neural networks. US
Patent App. 17/891,668.

Chow, L.S., Rajagopal, H., Paramesran, R., Initiative, A.D.N., et al., 2016. Cor-
relation between subjective and objective assessment of magnetic resonance
(mr) images. Magnetic resonance imaging 34, 820–831.

Chung, H., Ye, J.C., 2022. Score-based diffusion models for accelerated mri.

Medical image analysis 80, 102479.

De Feyter, H.M., Behar, K.L., Corbin, Z.A., Fulbright, R.K., Brown, P.B.,
McIntyre, S., Nixon, T.W., Rothman, D.L., de Graaf, R.A., 2018. Deu-
terium metabolic imaging (dmi) for mri-based 3d mapping of metabolism in
vivo. Science advances 4, eaat7314.

De Graaf, R.A., 2019. In vivo NMR spectroscopy: principles and techniques.

John Wiley & Sons.

Dhariwal, P., Nichol, A., 2021. Diffusion models beat gans on image synthesis.

Advances in neural information processing systems 34, 8780–8794.

Dong, S., 2024. Data-Driven Methods for Super-Resolution Magnetic Reso-

nance Spectroscopic Imaging. Ph.D. thesis. Yale University.

Siyuan Dong et al. / Medical Image Analysis (2024)

13

Dong, S., Chen, E.Z., Zhao, L., Chen, X., Liu, Y., Chen, T., Sun, S., 2022a. In-
vertible sharpening network for mri reconstruction enhancement, in: Inter-
national Conference on Medical Image Computing and Computer-Assisted
Intervention, Springer. pp. 582–592.

Dong, S., De Feyter, H.M., Thomas, M.A., de Graaf, R.A., Duncan, J.S., 2020.
A deep learning method for sensitivity enhancement in deuterium metabolic
imaging (dmi), in: Proceedings of the 28th Annual Meeting of ISMRM.
Dong, S., Feyter, H.M.D., Thomas, M.A., de Graaf, R.A., Duncan, J.S., 2023.
Preserved edge convolutional neural network for sensitivity enhancement of
deuterium metabolic imaging (dmi). arXiv:2309.04100.

Dong, S., Hangel, G., Bogner, W., Trattnig, S., R¨ossler, K., Widhalm, G.,
De Feyter, H.M., De Graaf, R.A., Duncan, J.S., 2021. High-resolution mag-
netic resonance spectroscopic imaging using a multi-encoder attention u-net
with structural and adversarial loss, in: 2021 43rd Annual International Con-
ference of the IEEE Engineering in Medicine & Biology Society (EMBC),
IEEE. pp. 2891–2895.

Dong, S., Hangel, G., Bogner, W., Widhalm, G., R¨ossler, K., Trattnig, S.,
You, C., de Graaf, R., Onofrey, J.A., Duncan, J.S., 2022b. Multi-scale
super-resolution magnetic resonance spectroscopic imaging with adjustable
sharpness, in: International Conference on Medical Image Computing and
Computer-Assisted Intervention, Springer. pp. 410–420.

Dong, S., Hangel, G., Chen, E.Z., Sun, S., Bogner, W., Widhalm, G., You, C.,
Onofrey, J.A., de Graaf, R., Duncan, J.S., 2022c. Flow-based visual quality
enhancer for super-resolution magnetic resonance spectroscopic imaging,
in: MICCAI Workshop on Deep Generative Models, Springer. pp. 3–13.
Dong, S., Shewarega, A., Chapiro, J., Cai, Z., Hyder, F., Coman, D., Duncan,
J.S., 2024. High-resolution extracellular ph imaging of liver cancer with
multiparametric mr using deep image prior. NMR in Biomedicine , e5145.
Elfwing, S., Uchibe, E., Doya, K., 2018. Sigmoid-weighted linear units for
neural network function approximation in reinforcement learning. Neural
networks 107, 3–11.

Goodfellow, I., Pouget-Abadie, J., Mirza, M., Xu, B., Warde-Farley, D., Ozair,
S., Courville, A., Bengio, Y., 2020. Generative adversarial networks. Com-
munications of the ACM 63, 139–144.

Hangel, G., Cadrien, C., Lazen, P., Furtner, J., Lipka, A., Heˇckov´a, E., Hingerl,
L., Motyka, S., Gruber, S., Strasser, B., et al., 2020. High-resolution
metabolic imaging of high-grade gliomas using 7t-crt-fid-mrsi. NeuroIm-
age: Clinical 28, 102433.

Hangel, G., Jain, S., Springer, E., Heˇckov´a, E., Strasser, B., Povaˇzan, M., Gru-
ber, S., Widhalm, G., Kiesel, B., Furtner, J., et al., 2019. High-resolution
metabolic mapping of gliomas via patch-based super-resolution magnetic
resonance spectroscopic imaging at 7t. Neuroimage 191, 587–595.

Hingerl, L., Strasser, B., Moser, P., Hangel, G., Motyka, S., Heckova, E., Gru-
ber, S., Trattnig, S., Bogner, W., 2020. Clinical high-resolution 3d-mr spec-
Investigative radiology 55,
troscopic imaging of the human brain at 7 t.
239–248.

Ho, J., Jain, A., Abbeel, P., 2020. Denoising diffusion probabilistic models.

Advances in neural information processing systems 33, 6840–6851.

Huang, X., Belongie, S., 2017. Arbitrary style transfer in real-time with adap-
tive instance normalization, in: Proceedings of the IEEE international con-
ference on computer vision, pp. 1501–1510.

Iqbal, Z., Nguyen, D., Hangel, G., Motyka, S., Bogner, W., Jiang, S., 2019.
Super-resolution 1h magnetic resonance spectroscopic imaging utilizing
deep learning. Frontiers in oncology 9, 1010.

Jain, S., Sima, D.M., Sanaei Nezhad, F., Hangel, G., Bogner, W., Williams, S.,
Van Huffel, S., Maes, F., Smeets, D., 2017. Patch-based super-resolution
of mr spectroscopic images: application to multiple sclerosis. Frontiers in
neuroscience 11, 13.

Kasten, J., Klauser, A., Lazeyras, F., Van De Ville, D., 2016. Magnetic reso-
nance spectroscopic imaging at superresolution: overview and perspectives.
Journal of Magnetic Resonance 263, 193–208.

Kazerouni, A., Aghdam, E.K., Heidari, M., Azad, R., Fayyaz, M., Haci-
haliloglu, I., Merhof, D., 2022. Diffusion models for medical image analysis:
A comprehensive survey. arXiv preprint arXiv:2211.07804 .

Kingma, D.P., Ba, J., 2014. Adam: A method for stochastic optimization. arXiv

preprint arXiv:1412.6980 .

Lam, F., Liang, Z.P., 2014. A subspace approach to high-resolution spectro-

scopic imaging. Magnetic resonance in medicine 71, 1349–1357.

Li, H., Yang, Y., Chang, M., Chen, S., Feng, H., Xu, Z., Li, Q., Chen, Y.,
2022a. Srdiff: Single image super-resolution with diffusion probabilistic
models. Neurocomputing 479, 47–59.

Li, X., Strasser, B., Neuberger, U., Vollmuth, P., Bendszus, M., Wick, W., Di-

etrich, J., Batchelor, T.T., Cahill, D.P., Andronesi, O.C., 2022b. Deep learn-
ing super-resolution magnetic resonance spectroscopic imaging of brain
metabolism and mutant isocitrate dehydrogenase glioma. Neuro-oncology
advances 4, vdac071.

Li, Y., Sixou, B., Peyrin, F., 2021. A review of the deep learning methods for

medical images super resolution problems. Irbm 42, 120–133.

Liang, J., Lugmayr, A., Zhang, K., Danelljan, M., Van Gool, L., Timofte, R.,
2021. Hierarchical conditional flow: A unified framework for image super-
resolution and image rescaling, in: Proceedings of the IEEE/CVF Interna-
tional Conference on Computer Vision, pp. 4076–4085.

Lu, C., Zhou, Y., Bao, F., Chen, J., Li, C., Zhu, J., 2022. Dpm-solver++: Fast
solver for guided sampling of diffusion probabilistic models. arXiv preprint
arXiv:2211.01095 .

Lugmayr, A., Danelljan, M., Van Gool, L., Timofte, R., 2020. Srflow: Learn-
ing the super-resolution space with normalizing flow, in: Computer Vision–
ECCV 2020: 16th European Conference, Glasgow, UK, August 23–28,
2020, Proceedings, Part V 16, Springer. pp. 715–732.

Muckley, M.J., Riemenschneider, B., Radmanesh, A., Kim, S., Jeong, G., Ko,
J., Jun, Y., Shin, H., Hwang, D., Mostapha, M., et al., 2021. Results of the
2020 fastmri challenge for machine learning mr image reconstruction. IEEE
transactions on medical imaging 40, 2306–2317.

Nassirpour, S., Chang, P., Henning, A., 2018. High and ultra-high resolution
metabolite mapping of the human brain using 1h fid mrsi at 9.4 t. Neuroim-
age 168, 211–221.

Nichol, A.Q., Dhariwal, P., 2021.

Improved denoising diffusion probabilis-
tic models, in: International Conference on Machine Learning, PMLR. pp.
8162–8171.

Peng, C., Guo, P., Zhou, S.K., Patel, V.M., Chellappa, R., 2022. Towards per-
formant and reliable undersampled mr reconstruction via diffusion model
sampling, in: International Conference on Medical Image Computing and
Computer-Assisted Intervention, Springer. pp. 623–633.

Pouwels, P.J., Frahm, J., 1998. Regional metabolite concentrations in human
brain as determined by quantitative localized proton mrs. Magnetic reso-
nance in medicine 39, 53–60.

Provencher, S.W., 2014. Lcmodel & lcmgui user’s manual. LCModel version

6.

Rezende, D., Mohamed, S., 2015. Variational inference with normalizing flows,
in: International conference on machine learning, PMLR. pp. 1530–1538.
Saharia, C., Ho, J., Chan, W., Salimans, T., Fleet, D.J., Norouzi, M., 2022. Im-
age super-resolution via iterative refinement. IEEE Transactions on Pattern
Analysis and Machine Intelligence 45, 4713–4726.

Smith, S.M., Jenkinson, M., Woolrich, M.W., Beckmann, C.F., Behrens, T.E.,
Johansen-Berg, H., Bannister, P.R., De Luca, M., Drobnjak, I., Flitney, D.E.,
et al., 2004. Advances in functional and structural mr image analysis and
implementation as fsl. Neuroimage 23, S208–S219.

Sohl-Dickstein, J., Weiss, E., Maheswaranathan, N., Ganguli, S., 2015. Deep
unsupervised learning using nonequilibrium thermodynamics, in: Interna-
tional conference on machine learning, PMLR. pp. 2256–2265.

Song, Y., Ermon, S., 2019. Generative modeling by estimating gradients of the
data distribution. Advances in neural information processing systems 32.
Song, Y., Sohl-Dickstein, J., Kingma, D.P., Kumar, A., Ermon, S., Poole, B.,
2020. Score-based generative modeling through stochastic differential equa-
tions. arXiv preprint arXiv:2011.13456 .

Wang, Z., Chen, J., Hoi, S.C., 2020. Deep learning for image super-resolution:
A survey. IEEE transactions on pattern analysis and machine intelligence
43, 3365–3387.

Wang, Z., Simoncelli, E.P., Bovik, A.C., 2003. Multiscale structural similarity
for image quality assessment, in: The Thrity-Seventh Asilomar Conference
on Signals, Systems & Computers, 2003, Ieee. pp. 1398–1402.

Winkler, C., Worrall, D., Hoogeboom, E., Welling, M., 2019. Learning likeli-
hoods with conditional normalizing flows. arXiv preprint arXiv:1912.00042
.

Yang, L., Zhang, Z., Song, Y., Hong, S., Xu, R., Zhao, Y., Shao, Y., Zhang, W.,
Cui, B., Yang, M.H., 2022. Diffusion models: A comprehensive survey of
methods and applications. arXiv preprint arXiv:2209.00796 .

Zhang, R., Isola, P., Efros, A.A., Shechtman, E., Wang, O., 2018. The unrea-
sonable effectiveness of deep features as a perceptual metric, in: Proceed-
ings of the IEEE conference on computer vision and pattern recognition, pp.
586–595.

Zhao, H., Gallo, O., Frosio, I., Kautz, J., 2016. Loss functions for image restora-
tion with neural networks. IEEE Transactions on computational imaging 3,
47–57.

14

Siyuan Dong et al. / Medical Image Analysis (2024)

Zheng, H., He, P., Chen, W., Zhou, M., 2022. Truncated diffusion probabilis-
tic models and diffusion-based adversarial auto-encoders, in: The Eleventh
International Conference on Learning Representations.

Zhou, B., Schlemper, J., Dey, N., Salehi, S.S.M., Sheth, K., Liu, C., Duncan,
J.S., Sofka, M., 2022. Dual-domain self-supervised learning for accelerated
non-cartesian mri reconstruction. Medical Image Analysis 81, 102538.
Ziegs, T., Wright, A.M., Henning, A., 2023. Test–retest reproducibility of hu-
man brain multi-slice 1h fid-mrsi data at 9.4 t after optimization of lipid reg-
ularization, macromolecular model, and spline baseline stiffness. Magnetic
resonance in medicine 89, 11–28.

Supplementary Material

Fig. S1. Study of three extremely low resolutions. This is an example of
the images provided to the neuroradiologists to give the scores in Fig.10.
The low-resolutions at 6×6, 4×4 and 2×2 are shown in (a), (b) and (c). The
tumor is delineated by the red dashed line in FLAIR.

(a)(b)(c)