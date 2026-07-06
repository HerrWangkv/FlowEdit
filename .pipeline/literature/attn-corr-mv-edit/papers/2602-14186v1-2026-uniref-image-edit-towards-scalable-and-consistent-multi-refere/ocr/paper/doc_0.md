UniRef-Image-Edit: Towards Scalable and Consistent Multi-Reference
Image Editing

February 17, 2026

Hongyang Wei1,2∗ Bin Wen2∗† Yancheng Long4 Yankai Yang4 Yuhang Hu2
Tianke Zhang2 Wei Chen2 Haonan Fan2 Kaiyu Jiang2 Jiankang Chen2
Changyi Liu2 Kaiyu Tang2 Haojie Ding2 Xiao Yang2 Jia Sun2 Huaiqing Wang2
Zhenyu Yang2 Xinyu Wei3 Xianglong He1 Yangguang Li5 Fan Yang2
Tingting Gao2 Lei Zhang3† Guorui Zhou2 Han Li2
1Tsinghua University 2Kuaishou Technology 3Hong Kong Polytechnic University
4Harbin Institute of Technology, Shenzhen 5CUHK MMLab

Abstract

We present UniRef-Image-Edit, a high-performance multi-modal generation system that
unifies single-image editing and multi-image composition within a single framework.
Existing diffusion-based editing methods often struggle to maintain consistency across
multiple conditions due to limited interaction between reference inputs. To address this,
we introduce Sequence-Extended Latent Fusion (SELF), a unified input representation
that dynamically serializes multiple reference images into a coherent latent sequence.
During a dedicated training stage, all reference images are jointly constrained to fit within
a fixed-length sequence under a global pixel-budget constraint. This design enables
SELF to accommodate an arbitrary number of reference images at inference time without
requiring any architectural modifications, while preserving both computational efficiency
and representational consistency. Building upon SELF, we propose a two-stage training
framework comprising supervised fine-tuning (SFT) and reinforcement learning (RL).
In the SFT stage, we jointly train on single-image editing and multi-image composition
tasks to establish a robust generative prior. We adopt a progressive sequence length
training strategy, in which all input images are initially resized to a total pixel budget
of 10242, and are then gradually increased to 15362 and 20482 to improve visual fidelity
and cross-reference consistency. This gradual relaxation of compression enables the
model to incrementally capture finer visual details while maintaining stable alignment
across references. For the RL stage, we introduce Multi-Source GRPO (MSGRPO), to our
knowledge the first reinforcement learning framework tailored for multi-reference image
generation. MSGRPO optimizes the model to reconcile conflicting visual constraints,
significantly enhancing compositional consistency. Furthermore, to overcome the scarcity
of high-quality training data, we construct a comprehensive data pipeline covering
collection, filtration, annotation, and synthesis. Extensive experiments demonstrate that
UniRef-Image-Edit achieves state-of-the-art performance across single-image editing
and multi-image composition benchmarks, significantly improving consistency and
controllability under complex user instructions. We will open-source the code, models,
training data, and reward data for community research purposes.

6
2
0
2

b
e
F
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
6
8
1
4
1
.
2
0
6
2
:
v
i
X
r
a

1

Introduction

The landscape of generative computer vision (Google, 2025; Wei et al., 2025c; Wang et al., 2025b) has
recently shifted towards unified frameworks capable of handling both single-image editing and multi-
image composition. While proprietary and open-source models such as Nano Banana (Google, 2025),
Seedream 4.0 (Seedream et al., 2025), and Qwen-Image-Edit-2511 (QwenLM, 2025b) have demonstrated
impressive capabilities in these domains, the specific methodologies used to train them for complex
multi-image fusion tasks remain undisclosed. This lack of transparency creates a significant barrier for
the research community. Furthermore, existing open-source models typically assume a fixed and small
number of references, or require architectural modifications when scaling to multiple inputs. For instance,
Qwen-Image-Edit-2511 (QwenLM, 2025b) imposes strict constraints on the number of reference inputs
(typically limited to 2-3 images). This limitation hinders their flexibility in real-world scenarios, where
the number of available reference images can vary significantly across tasks and users. Moreover, naively
aggregating multiple references often leads to inefficient computation and inconsistent representations.

∗ Equal contribution.

† Corresponding author.

1

 
 
 
 
 
 
Figure 1: Showcase of versatile capabilities in single-image editing.

2

Figure 2: Showcase of versatile capabilities in multi-image composition.

To democratize high-performance multi-modal editing and break these scalability limits, we present
UniRef-Image-Edit. Unlike prior works that rely on opaque training recipes or specialized, restricted
architectures, UniRef-Image-Edit is built upon a simple, scalable, and fully open-source training paradigm.
We introduce Sequence-Extended Latent Fusion (SELF), a unified input representation that enables flexible
and scalable conditioning on multiple reference images. Instead of treating references as independent
inputs, SELF dynamically serializes all reference images into a single latent sequence, allowing the model
to process them in a coherent and order-aware manner. By enforcing a global pixel-budget constraint
during training, SELF learns to accommodate an arbitrary number of reference images within a fixed-
length latent sequence. As a result, the proposed approach supports variable-sized reference sets at
inference time without any architectural changes, offering a simple yet effective solution for scalable
multi-reference image generation.

We further propose a two-stage training framework that effectively operationalizes this architecture. In
the SFT stage, we jointly train the model on single-image editing and multi-image composition tasks to
establish a strong and transferable generative prior. Furthermore, we adopt a progressive sequence length
training strategy, in which the total pixel budget of the serialized reference images is gradually increased
over the course of training. This curriculum allows the model to incrementally capture finer-grained
visual details while preserving cross-reference coherence, leading to improved visual fidelity and more
stable multi-image alignment. We demonstrate that by combining a robust SFT stage with our novel
MSGRPO algorithm, the model achieves state-of-the-art alignment and fidelity. Crucially, to fuel this
data-hungry process, we construct and release a comprehensive data pipeline designed to synthesize high-
quality multi-modal instruction data. This pipeline leverages the reasoning power of GPT-5 (OpenAI,
2025) for instruction generation and the generative capability of Nano Banana Pro (Google, 2025) for
image synthesis, ensuring a high ceiling for model training.

3

In summary, our contributions are as follows:

• We propose UniRef-Image-Edit, a unified framework that seamlessly handles both single-image

editing and multi-image composition tasks, along with its full training recipe.

• We introduce SELF, an unified input representation innovation that supporting arbitrary multi-

reference inputs.

• We present MSGRPO, the first RL framework specifically designed for multi-reference image gen-
eration, which significantly improves the model’s ability to balance competing visual constraints.

• We construct a comprehensive data pipeline involving GPT-5 and Nano Banana Pro, to facilitate

future research in multi-modal image editing.

2 Related Work

Our work advances the capabilities of multi-modal generation by unifying single-image editing and multi-
image composition. Below, we review the development of these fields, ranging from early text-guided
editing to recent advances in multi-reference condition injection and alignment techniques.

Single-Image Editing. The evolution of image editing (Wu et al., 2025b; Wei et al., 2025a; 2026) has
changed from global stylistic changes to precise instruction-based manipulation. Early inversion-based
methods like Null-text Inversion (Mokady et al., 2023) focused on reconstructing images from latent
representations, though often at a high computational cost. Subsequent approaches introduced explicit
spatial guidance, such as ControlNet (Zhang et al., 2023) and IP-Adapter (Ye et al., 2023), to better
align generation with user prompts. Recently, instruction-tuned models like ICEdit (Zhang et al., 2025)
and Step1X-Edit (Liu et al., 2025c) have significantly improved generalization. These capabilities are
increasingly integrated into general-purpose MLLMs, exemplified by systems such as BAGEL (Deng
et al., 2025), Qwen-Image (Wu et al., 2025b), and GPT Image 1 (OpenAI, 2025), establishing a strong
foundation for single-turn visual manipulation.

Multi-Image Composition. While single-image editing has matured, multi-image composition remains a
frontier challenge. It requires combining elements from multiple references into a cohesive whole. Recent
high-performance models have begun to address this by enhancing identity and style preservation across
inputs. Nano-Banana (Google, 2025) and Seedream4 (ByteDance, 2025) have demonstrated superior capa-
bility in maintaining subject consistency in complex scenes. Notably, Qwen-Image-Edit-2509 (QwenLM,
2025a) advanced this further by introducing explicit support for multi-image concatenation (e.g., per-
son+product, person+scene), allowing for more structured composition. However, these methods
typically rely on fixed input schemas. UniRef-Image-Edit overcomes this limitation with Sequence-
Extended Latent Fusion (SELF), enabling the flexible ingestion of an arbitrary number of reference images
without architectural constraints.

Reinforcement Learning in Generative Models. Reinforcement Learning from Human Feedback
(RLHF) (Ouyang et al., 2022) has become the standard for aligning LLMs, and its adaptation to vi-
sual generation is a rapidly emerging trend. Flow-GRPO (Liu et al., 2025a) marked a milestone as the first
framework to successfully apply RL to Text-to-Image (T2I) generation, optimizing flow matching models
against human preferences. Following this, Skywork UniPic 2.0 (Wei et al., 2025a) became the first to
implement RL specifically for single-image editing, utilizing rewards to enhance instruction adherence.
Despite these advances, no existing framework has addressed the conflicting constraints inherent in
combining multiple visual sources. UniRef-Image-Edit bridges this gap as the first system to introduce
RL for multi-image composition, employing our proposed Multi-Source GRPO (MSGRPO) to rigorously
align the model with complex, multi-reference user instructions.

3 Method

We propose a two-stage training framework to empower the MMDiT with scalable multi-reference
editing capabilities. Our approach leverages Sequence-Extended Latent Fusion (SELF) to unify the input
representation across both SFT and RL stages. This ensures architectural consistency while progressively
refining the model’s alignment with complex user instructions. Conceptually, SFT provides the capability
prior (learning "how" to attend to multiple images), while RL provides the alignment posterior (learning
"what" constitutes a high-quality, harmonious composition).

4

Figure 3: Overview of the UniRef-Image-Edit framework. (Left) The Sequence-Extended Latent Fusion
(SELF) architecture serializes multiple reference images into a unified sequence. (Right) The two-stage
training pipeline comprising SFT and MSGRPO.

3.1 Sequence-Extended Latent Fusion

To enable robust editing conditioned on variable visual inputs, we reconstruct the diffusion input
representation. Our framework incorporates a set of K reference images Ire f = {I1, I2, ..., IK} directly into
the primary sequence.

We utilize a VAE encoder E to map each reference image Ik and the noisy target image xt into the
latent space. We then construct a unified latent sequence Zinput by concatenating these latents along the
sequence length dimension:

Zinput = [zt; ϕ(z1); ϕ(z2); ...; ϕ(zK)]

(1)

Here, zt denotes the noisy latent at timestep t, and zk = E (Ik) represents the latent of the k-th reference.
The function ϕ(·) applies 2D-aware patchification, preserving spatial structure metadata (e.g., aspect
ratios) essential for Rotary Positional Embeddings (RoPE).

This design allows the Transformer backbone Tθ to perform global self-attention across the target gen-
eration and all reference concepts simultaneously. The noise prediction is then obtained by slicing the
output sequence:

ϵθ(zt, t, ctxt, Ire f ) = Tθ(Zinput, t, ctxt)[:, : Lt]

(2)

where Lt is the sequence length of the target latent zt. This architecture facilitates all-to-all interactions,
allowing the model to dynamically attend to specific regions of any reference image during the generation
process.

3.2 Supervised Fine-Tuning

In the first stage, we adapt the pretrained single-image editing model to support multiple inputs via
a joint training strategy. Following the architectural paradigm of Qwen-Image-Edit (Wu et al., 2025a),
our framework adopts a standard double-stream MMDiT backbone. Specifically, we separately feed

5

VAEEncoderVAEEncoderTarget ImageQwen2.5VLInput ImagesInput Prompt...MMDiT BackBoneScalable Sequence 102421536220482(a) Sequence-Extended Latent Fusion (SELF)(b) Two-Stage Training PipelineStage I: SFTStage II: Multi-Source GRPOFlow Matching Training ObjectiveSFT CheckpointProgressive Sequence10242 -> 15362 ->20482Training DatasetSingle & Multi-ImageReward (Gemini-3-Flash)Multi Input ImagesPolicy ModelSampled ImageGRPOAlgorithmall reference images into Qwen2.5-VL (Bai et al., 2025) and the VAE encoder to extract comprehensive
semantic and reconstructive representations, respectively. This dual-encoding mechanism enables the
editing module to strike a robust balance between preserving high-level semantic consistency and
maintaining low-level visual fidelity across multiple inputs.

Training Objective. We adopt a flow matching objective to fine-tune the model, which facilitates
stable learning dynamics via Ordinary Differential Equations (ODEs). Formally, let x0 denote the latent
representation of the ground-truth target image encoded by the VAE, i.e., x0 = E (Igt). A random noise
vector x1 is sampled from a standard multivariate normal distribution N (0, I).

To unify the multi-image conditions, we define the guidance latent h as our unified latent sequence
Zinput, which concatenates the noisy target latent with the dual-encoded reference features (as defined in
Eq. 1). During training, a timestep t is sampled from a logit-normal distribution. We define the forward
interpolation process between data and noise as:

xt = tx0 + (1 − t)x1

(3)

Correspondingly, the ground truth velocity field vt that transports the probability density path is defined
as vt = dxt

dt = x0 − x1.

The model is trained to predict this target velocity conditioned on the multi-reference sequence Zinput
and the editing instruction ctext. The optimization objective is the Mean Squared Error (MSE) between
the predicted velocity vθ and the ground truth vt:

LSFT = Ex0,x1,t,Zinput

(cid:104)

||vθ(xt, t, Zinput, ctext) − (x0 − x1)||2
2

(cid:105)

(4)

By minimizing this objective, UniRef-Image-Edit learns to reconstruct the target image x0 from noise x1
by aggregating visual cues from the unified sequence Zinput.

3.3 MSGRPO

While SFT establishes the capability for multi-image conditioning, the model may still struggle to balance
competing visual constraints (e.g., maintaining the identity of Image A while transferring the style of
Image B). To address this, we introduce a reinforcement learning stage using Multi-Source Group Relative
Policy Optimization (MSGRPO). Following the SFT stage, we employ the MSGRPO algorithm to first
conduct RL on multi-image composition tasks to enhance compositional performance. Subsequently,
to mitigate the degradation of single-image editing capabilities, we perform single-image editing RL
training.

Rewards. To address the lack of precise reward models for complex fusion tasks, we adopt the LLM-
as-a-Judge paradigm to construct a scalable reward mechanism. Following the evaluation principles of
VIEScore (Ku et al., 2024), we utilize Gemini 3 Flash (Google, 2025) as the evaluator, employing carefully
designed prompt templates that extend standard editing metrics to support multi-image inputs. We
open-source all reward data generated from online evaluations using Gemini 3 Flash to facilitate and
advance research within the community.

Our multi-reference prompts explicitly instruct the MLLM to assess the generation from three critical
dimensions:

• Multi-Source Integration: We verify whether the generated image successfully incorporates

specific visual elements from all N input references as defined in the instruction.

• Feature Consistency: We evaluate whether the intrinsic characteristics (e.g., facial identity, object
geometry) of the source subjects are preserved after fusion, penalizing any over-editing or
identity loss.

• Visual Quality: We assess the naturalness of the fusion (e.g., lighting coherence) and the presence

of artifacts.

By optimizing the weighted sum of these scores via MSGRPO algorithm, UniRef-Image-Edit learns to sat-
isfy complex human aesthetic standards and logical constraints that are otherwise explicitly undefinable.

Exploration via SDE Sampling. Standard flow matching inference relies on Ordinary Differential
Equations (ODEs), which are deterministic and unsuitable for the exploration required in RL. To introduce
necessary randomness for policy exploration, we reformulate the sampling process as a Stochastic

6

Differential Equation (SDE). Given the unified input sequence Zinput (containing references Ire f and text
ctxt), the forward sampling process is defined as:

(cid:18)

dxt =

vθ(Zinput, t) +

σ2
t
2t

(xt + (1 − t)vθ(Zinput, t))

(cid:19)

dt + σtdw

(5)

where σt controls the magnitude of randomness. Using Euler-Maruyama discretization, we sample a
group of G trajectories {xi

i=1 for each prompt. The discrete update step is derived as:

T, ..., xi

0}G

xt+∆t = xt +

(cid:20)

vθ +

σ2
t
2t

(xt + (1 − t)vθ)

(cid:21)

∆t + σt

√

∆tϵ

(6)

where vθ denotes vθ(Zinput, t). This stochastic sampling enables the model to explore diverse composition
strategies around the mean trajectory learned during SFT.

Group Relative Policy Optimization. For each input, we generate a group of G outputs {y1, ..., yG}
and evaluate them using our multi-visual reward model R. The advantage Ai for the i-th sample is
normalized within the group to reduce variance:

Ai =

R(yi) − mean({R(yj)}G
std({R(yj)}G

j=1)

j=1)

(7)

The training objective maximizes this advantage while constraining the policy shift. A key benefit of
combining GRPO with flow matching is that the KL-divergence between the current policy πθ and the
reference SFT model πre f can be solved in a closed form, avoiding computationally expensive Monte
Carlo estimation. The final loss function is:

LGRPO = E

(cid:34)

(cid:16)

1
G

G
∑
i=1

S(ri, Ai) − βDKL(πθ||πre f )

(cid:35)

(cid:17)

(8)

where S(ri, Ai) = min(ri Ai, clip(ri, 1 − ϵ, 1 + ϵ)Ai) represents the PPO-style surrogate objective, and ri is
the probability ratio. The KL term is explicitly calculated as:

DKL(πθ||πre f ) =

∆t
2

(cid:18) σt(1 − t)
2t

+

1
σt

(cid:19)2

||vθ(Zinput, t) − vre f (Zinput, t)||2

(9)

Here, vre f is the frozen velocity field from the SFT stage. By minimizing the velocity difference explic-
itly, MSGRPO ensures improved alignment capability in both single-image editing and multi-image
composition.

3.4 Data Pipeline

Central to our success is the construction of a high-quality synthetic dataset that simulates complex
editing scenarios. Existing public datasets often lack the complexity required for scalable multi-image
composition. To address this, we design an automated data factory comprising four distinct steps:

• Collection: We aggregate a massive corpus of raw source images covering diverse domains
to ensure robust generalization. (1) For Human Subjects: We combine high-quality real-world
samples from VITON-HD with synthetic generations from Qwen-Image (Wu et al., 2025b) and Z-
image (Team, 2025). This hybrid approach ensures a rich distribution of demographic attributes,
poses, and lighting conditions. (2) For Objects and Garments: We utilize the Subjects200K dataset
to provide fine-grained object details and diverse texture patterns suitable for insertion and
replacement tasks.

• Filtration: To ensure high aesthetic standards and strict safety compliance, we employ advanced
Multimodal LLMs, specifically GPT-5 (OpenAI, 2025), as a dual-filter. We prompt the model
to discard images with low resolution, aesthetic artifacts, or Non-Consensual Sexual Content
(NSFW), ensuring the purity of the training source.

7

• Annotation: We leverage the superior reasoning capabilities of GPT-5 to generate complex editing
instructions. Unlike simple captioning, GPT-5 is prompted to analyze the visual relationships
between multiple source images and formulate “multi-constraint” prompts (e.g., “Generate a
scene where the person from Image A is wearing the jacket from Image B and holding the guitar from
Image C”). This bridges the semantic gap between visual inputs and textual instructions.

• Synthesis: To obtain high-fidelity ground-truth target images, we adopt a task-specific synthesis
strategy utilizing state-of-the-art proprietary models. (1) For Human-Object Interaction (HOI): We
employ Nano Banana Pro (Google, 2025), renowned for its physical coherence, to synthesize
realistic interactions between subjects and objects. (2) For Multi-Person Interaction: We employ
Seedream 4.0 (Seedream et al., 2025), which excels in spatial arrangement, to synthesize complex
scenes involving multiple characters. This distillation process effectively transfers the capabilities
of these SOTA closed-source models into the UniRef-Image-Edit framework.

UniRef-40k Dataset. As a result of this robust pipeline, we construct and open-source UniRef-40k,
a specialized dataset tailored for multi-reference fusion. It comprises 20k samples for human–object
interaction tasks and 20k samples for multi-person interaction tasks. We release this dataset to the
community to facilitate further research in complex multi-modal image editing.

4 Experiments

4.1 Implementation Details

SFT. We perform full-parameter fine-tuning on the pretrained single-image editing model, Qwen-Image-
Edit (Wu et al., 2025a), adapting it to the multi-reference domain. Our training corpus consists of 1.8M
image-instruction pairs. This includes 0.8M samples from public datasets (MICo-150K (Wei et al., 2025b),
Nano-consistent-150k (Ye et al., 2025a), Pico-banana-400k (Qian et al., 2025), DressCode-MR (Chong
et al., 2025), MUSAR-Gen (Guo et al., 2025), OpenGPT-4o-Image (Chen et al., 2025b), Echo-4o-Image (Ye
et al., 2025a), ShareGPT-4o-Image (Chen et al., 2025a)) and 1M internal synthetic samples. We train for
50k steps with a global batch size of 512 distributed across 128 NVIDIA H800 GPUs. We utilize the
AdamW optimizer with β1 = 0.9, β2 = 0.95, ϵ = 10−8, and a weight decay of 0.05. A cosine learning
rate schedule is applied with a peak learning rate of 4 × 10−4. It should be noted that all results of
UniRef-Image-Edit / UniRef-Image-Edit-MSGRPO reported in this paper are based on SFT weights
trained with a sequence length of 10242. We will update the results for sequence lengths of 15362 and
20482 in future work.

RL. To ensure robust alignment, we apply our proposed MSGRPO algorithm in a single-stage RL
training pipeline, initialized from the SFT checkpoint. Specifically, the model is optimized exclusively
for multi-image composition using the MICo-150K dataset(Wei et al., 2025b), with the goal of enhancing
compositional reasoning and multi-image integration capabilities. We employ a sampling timestep of
T = 25, a group size G = 16, a noise level a = 1.5, and an image resolution of 512 × 512. The KL ratio β is
fixed at 0. For parameter-efficient fine-tuning, we adopt LoRA with a rank r = 64 and α = 128. Training
is conducted for 200 optimization steps on 48 NVIDIA H800 GPUs, using a global batch size of 192 and a
learning rate of 3 × 10−4. We utilize the Adam optimizer (β1 = 0.9, β2 = 0.999, ϵ = 10−8) with a weight
decay of 1 × 10−4. Reward signals are provided by Gemini 3 Flash (Google, 2025), which evaluates
model outputs along three dimensions: Editing Accuracy, Visual Quality, and Instruction Consistency, as
detailed in Sec. 3.3.

4.2 Experimental Setup

Baselines. We benchmark UniRef-Image-Edit against a comprehensive suite of state-of-the-art models:

• Proprietary Models: We compare against Nano Banana (Google, 2025), Seedream 4.0 (Seedream

et al., 2025), and GPT Image 1 [High] (Sima et al., 2024) using their official APIs.

• Open-Source Models: We evaluate UNO (Wu et al., 2025e), USO (Wu et al., 2025d), Qwen-
Image-Edit (Wu et al., 2025a), Qwen-Image-Edit-2509 (QwenLM, 2025a), Qwen-Image-Edit-
2511 (QwenLM, 2025b), OmniGen (Xiao et al., 2025), OmniGen2 (Wu et al., 2025c), UniPic3 (Wei
et al., 2026), BAGEL (Deng et al., 2025), Step1X-Edit (Liu et al., 2025b), UniWorld-V1 (Lin et al.,
2025), UniWorld-V2 (Li et al., 2025), and FLUX.1 Kontext [dev] (Labs et al., 2025), Echo-4o (Ye
et al., 2025a), and Scone (Wang et al., 2025a) using official weights.

8

Table 1: Quantitative comparison of existing models on OmniContext (Wu et al., 2025c) benchmark.
“Char. + Obj.” indicates Character + Object. Best results are highlighted in bold, and second-best results
are underlined.

Method

FLUX.1 Kontext [dev]
UNO
USO
BAGEL
UniWorld-V2
OmniGen2
Qwen-Image-Edit-2509
Echo-4o
Scone
Nano Banana
GPT Image 1 [High]
UniRef-Image-Edit

SINGLE ↑

MULTIPLE ↑

SCENE ↑

Character Object

Character Object Char. + Obj.

Character Object Char. + Obj.

Average ↑

8.07
7.15
8.03
7.00
8.45
8.17
8.56
8.34
8.34
8.79
8.96
8.65

7.97
6.72
7.55
7.04
8.44
7.63
8.41
8.27
8.52
9.12
8.91
9.24

-
3.56
3.32
5.32
7.87
7.26
7.92
8.13
8.24
8.27
8.90
8.80

-
6.46
6.10
6.69
8.22
7.03
8.37
8.14
8.14
8.60
8.95
8.95

-
4.90
4.56
6.74
7.95
7.56
7.79
8.11
8.30
7.71
8.81
8.79

-
2.72
2.77
3.94
5.36
7.02
5.23
7.07
7.06
7.63
8.92
8.64

-
4.89
5.38
5.77
7.47
6.90
7.70
7.73
7.88
7.65
8.40
8.63

-
4.76
5.09
5.73
6.98
6.64
6.86
7.77
7.63
6.81
8.44
8.54

-
5.14
5.35
6.03
7.59
7.28
7.60
7.95
8.01
8.07
8.78
8.78

Note: Since the original Qwen-Image-Edit does not natively support multi-image composition, we equip
it with our SELF inference framework, unlocking emergent fusion capabilities for fair comparison. For
the updated Qwen-Image-Edit-2509/2511 versions, which claim optimization for 2-3 inputs, we explicitly
test them on distinct subsets of 2-3 inputs and 4-6 inputs to rigorously evaluate scalability limits against
UniRef-Image-Edit.

Benchmarks.

• Single-Image Editing: We evaluate general performance on standard benchmarks GEdit (Liu

et al., 2025b) and ImgEdit (Ye et al., 2025b).

• Multi-image Composition: We evaluate the model’s multi-image composition capability using
MultiCom-Bench (Wei et al., 2026) and OmniContext (Wu et al., 2025c). OmniContext is designed
to assess a model’s ability to preserve subject fidelity across diverse contextual settings. It
comprises three evaluation metrics: Prompt Following (PF), Subject Consistency (SC), and an
Overall Score, which is computed as the geometric mean of the PF and SC scores. Following the
established evaluation protocol of VIEScore (Ku et al., 2024), OmniContext leverages GPT-4.1 to
assign scores on a 0–10 scale, while simultaneously providing detailed rationales to justify each
assessment. In addition, we employ MultiCom-Bench, a carefully curated benchmark consisting
of 200 high-quality image triplets, specifically designed to evaluate human–object interaction
(HOI) scenarios. Due to the larger number of input images involved in MultiCom-Bench, we
find that GPT-4.1 may be insufficient for reliable evaluation in this setting. Therefore, we adopt
the more advanced multimodal large language model Gemini 3 Flash(Google, 2025) to conduct
the evaluation on MultiCom-Bench.

Table 2: Quantitative comparison of existing models on MultiCom-Bench (Wei et al., 2026). Best results
are highlighted in bold, and second-best results are underlined.

Model

Qwen-Image-Edit
Qwen-Image-Edit-2509
Qwen-Image-Edit-2511
UniPic3
Nano Banana
Seedream 4.0
UniRef-Image-Edit
UniRef-Image-Edit-
MSGRPO

MultiCom-Bench

2-3 Images

4-6 Images Overall

0.5817
0.5163
0.4469
0.5861
0.6382
0.6018
0.5997
0.6180

0.2882
0.1089
0.0271
0.4482
0.4082
0.4739
0.4523
0.4616

0.4349
0.3126
0.2370
0.5171
0.5232
0.5372
0.5260
0.5398

4.3 Main Results

4.3.1 Multi-Image Composition

OmniContext. As shown in Table 1, UniRef-Image-Edit achieves best performance across all settings,
particularly excelling in multi-subject and scene-level evaluations, demonstrating strong subject consis-
tency under complex compositions.

9

Figure 4: Qualitative results of single-image editing and multi-image composition with English prompts
by UniRef-Image-Edit.

Figure 5: Qualitative results of single-image editing and multi-image composition with Chinese prompts
by UniRef-Image-Edit.

10

Change to a top-down angle for her while keeping the character's appearance and pose consistent.Design clothes in different styles for her without altering the character's pose or features.Put the hat from Image 1 on the girl in Image 2 while keeping the face unchanged.Put on the clothes from Image 1 for the girl in Image 2, keeping the face unchanged.Single Image EditingMulti-Image CompositionPrompt: 图1中女孩樱桃做的耳环换成大珍珠的材质Source ImagePrompt: 去除图中女孩后面的人，保持人脸不变Source ImagePrompt: 将图1女孩的上衣换成白色短袖Prompt: 图2中的女孩穿着图1的衣服Figure 6: Qualitative comparison of SOTA models on OmniContext (Wu et al., 2025c) benchmark.

MultiCom-Bench. As reported in Table 2, UniRef-Image-Edit demonstrates strong performance across
both low- and high-image-count settings, while its enhanced variant further achieves the best overall
score, highlighting the effectiveness and robustness of our approach for complex multi-image composition
tasks.

4.3.2 Single-Image Editing

GEdit. We evaluate our model on GEdit-Bench and compare it against state-of-the-art (SOTA) open-
source and proprietary models. GEdit-Bench evaluates image editing models using real-world user
instructions across 11 diverse categories, and measures performance with three evaluation metrics:
Semantic Consistency (SQ), Perceptual Quality (PQ), and Overall Score (O), each scored on a scale from
0 to 10. As shown in Table 3, our model achieves top-tier performance, outperforming all open-source
models on GEdit-Bench-EN, and is closely followed by the proprietary model Seedream 4.0.

ImgEdit.
ImgEdit-Bench focuses on evaluating a model’s capability in instruction following, editing
quality, and detail preservation. It covers nine common image editing tasks across diverse semantic
categories, comprising a total of 734 real-world test cases, each scored on a scale from 1 to 5. We adopt
the official metrics provided by the benchmark to ensure a fair comparison with competing baselines.
The results reported in Table 4 demonstrate that our model consistently delivers superior performance,
further validating its strong and balanced capabilities across multiple evaluation dimensions.

The results on both GEdit-Bench and ImgEdit-Bench indicate that UniRef-Image-Edit not only exhibits
leading performance in multi-image composition, but also maintains excellent single-image editing
capability, highlighting its robustness and versatility across diverse image editing scenarios.

5 Conclusion

In this work, we presented UniRef-Image-Edit, a comprehensive multi-modal generation framework
that seamlessly integrates single-image editing and multi-image composition. We introduced Sequence-
Extended Latent Fusion (SELF) to address the limitations of existing proprietary models, specifically
targeting their restricted input scalability and opaque training methodologies. This architectural innova-

11

Source ImagesInstructionPlace the white lotus flower in the small vase on the mantel above the fireplace, its delicate petals contrasting beautifully with the warm tones of the room, while the soft afternoon light enhances its vibrant yellow center, bringing a touch of nature into the cozy living space.UniRef-Image-EditNano BananaGPT-4oPlace the  mechanical component on a polished wooden table bathed in warm sunlight streaming through large, sheer curtains. Surround the component with an assortment of lush potted plants, including trailing ivy and succulents in ceramic pots, as well as a few open and closed books scattered around. The sunlight creates soft, nuanced shadows of both the component and the surrounding objects on the table's glossy surface. Reflections of green leaves dance gently on the wood grain, while faint dust particles float in the air, catching the light. A nearby vintage brass lamp stands unlit, adding an element of subtle texture and contrast to the serene scene.I want the woman from image 1 to stand in front of the blue sign with German text in the second image, reading it with a curious expression, while the worn and discolored wall behind the sign adds to the scene's character.Place the woman from the café scene kneeling on one knee in front of a large window on a rainy evening, adjusting the strap of her shoes, while her reflection in the glass shows her glancing upward with a tired expression. Raindrops streak down the glass, distorting the reflection slightly.The model of the old-fashioned bus now rests on the floor beneath the arches, its vibrant colors contrasting with the monochromatic tones of the serene architectural scene, while the individuals seated nearby glance curiously at the vintage vehicle, momentarily breaking the contemplative atmosphere.Table 3: Performance comparison on GEdit-Bench.

Model

FLUX.1 Kontext [Pro]
GPT Image 1 [High]
Nano Banana
Seedream 4.0

UniWorld-V1
OmniGen
OmniGen2
FLUX.1 Kontext [Dev]
BAGEL
Step1X-Edit
Qwen-Image-Edit
Qwen-Image-Edit-2509
UniRef-Image-Edit

GEdit-Bench-EN↑

GEdit-Bench-CN↑

G_SC G_PQ G_O G_SC G_PQ G_O

7.02
7.85
7.86
8.24

4.93
5.96
7.16
6.52
7.36
7.66
8.00
8.15
7.95

7.60
7.62
8.33
8.08

7.43
5.89
6.77
7.38
6.83
7.35
7.86
7.86
8.00

6.56
7.53
7.54
7.68

4.85
5.06
6.41
6.00
6.52
6.97
7.56
7.54
7.65

1.11
7.67
7.51
8.19

-
-
-
-
7.34
7.20
7.82
8.05
7.89

7.36
7.56
8.31
8.14

-
-
-
-
6.85
6.87
7.79
7.88
7.89

1.23
7.30
7.25
7.71

-
-
-
-
6.50
6.86
7.52
7.49
7.51

Table 4: Performance comparison on ImgEdit-Bench.

Model

Add Adjust Extract Replace Remove Background Style Hybrid Action Overall↑

FLUX.1 Kontext [Pro]
Seedream4.0
GPT Image 1 [High]
Nano Banana

OmniGen
Step1X-Edit
BAGEL
UniWorld-V1
OmniGen2
FLUX.1 Kontext [Dev]
Qwen-Image-Edit
Qwen-Image-Edit-2509
UniRef-Image-Edit

4.25
4.52
4.61
4.50

3.47
3.88
3.56
3.82
3.57
4.12
4.38
4.32
4.24

4.15
4.41
4.33
4.47

3.04
3.14
3.31
3.64
3.06
3.80
4.16
4.36
3.97

2.35
2.93
2.90
3.75

1.71
1.76
1.70
2.27
1.77
2.04
3.43
4.04
3.67

4.56
4.56
4.35
4.64

2.94
3.40
3.30
3.47
3.74
4.22
4.66
4.64
4.62

3.57
4.44
3.66
4.51

2.43
2.41
2.62
3.24
3.20
3.09
4.14
4.52
4.40

4.26
4.30
4.57
4.44

3.21
3.16
3.24
2.99
3.57
3.97
4.38
4.37
4.28

4.57
4.76
4.93
4.14

4.19
4.63
4.49
4.21
4.81
4.51
4.81
4.84
4.91

3.68
3.33
3.96
4.03

2.24
2.64
2.38
2.96
2.52
3.35
3.82
3.39
3.62

4.63
4.36
4.89
4.65

3.38
2.52
4.17
2.74
4.68
4.25
4.69
4.71
4.72

4.00
4.18
4.20
4.35

2.96
3.06
3.20
3.26
3.44
3.71
4.27
4.35
4.28

tion reformulates multi-reference editing as a unified sequence modeling task, enabling dense, all-to-all
interactions between the target and an arbitrary number of visual cues. To fully harness this architec-
ture, we proposed a robust two-stage training paradigm. We demonstrated that MSGRPO effectively
bridges the gap between capability and alignment by optimizing the model to reconcile conflicting visual
constraints under a "LLM-as-a-Judge" reward mechanism. Furthermore, we addressed the data scarcity
bottleneck by constructing a scalable, automated data pipeline. By releasing our code, training recipe,
model weights and data, we aim to democratize high-performance multi-modal editing and foster future
research into scalable, precise, and creative visual generation.

12

References

Shuai Bai, Keqin Chen, Xuejing Liu, Jialin Wang, Wenbin
Ge, Sibo Song, Kai Dang, Peng Wang, Shijie Wang,
Jun Tang, Humen Zhong, Yuanzhi Zhu, Mingkun
Yang, Zhaohai Li, Jianqiang Wan, Pengfei Wang, Wei
Ding, Zheren Fu, Yiheng Xu, Jiabo Ye, Xi Zhang, Tian-
bao Xie, Zesen Cheng, Hang Zhang, Zhibo Yang,
Haiyang Xu, and Junyang Lin. Qwen2.5-vl technical
report, 2025.

ByteDance. Seedream4: High-fidelity multi-image com-

position. Technical Report, 2025.

Junying Chen, Zhenyang Cai, Pengcheng Chen, Shu-
nian Chen, Ke Ji, Xidong Wang, Yunjin Yang, and
Benyou Wang. Sharegpt-4o-image: Aligning multi-
modal models with gpt-4o-level image generation,
2025a.

Zhihong Chen, Xuehai Bai, Yang Shi, Chaoyou Fu,
Huanyu Zhang, Haotian Wang, Xiaoyan Sun, Zhang
Zhang, Liang Wang, Yuanxing Zhang, Pengfei Wan,
and Yi-Fan Zhang. Opengpt-4o-image: A compre-
hensive dataset for advanced image generation and
editing, 2025b.

Zheng Chong, Yanwei Lei, Shiyue Zhang, Zhuandi He,
Zhen Wang, Xujie Zhang, Xiao Dong, Yiling Wu,
Dongmei Jiang, and Xiaodan Liang. Fastfit: Accel-
erating multi-reference virtual try-on via cacheable
diffusion models, 2025.

Chaorui Deng, Deyao Zhu, Kunchang Li, Chenhui Gou,
Feng Li, Zeyu Wang, Shu Zhong, Weihao Yu, Xiao-
nan Nie, Ziang Song, Guang Shi, and Haoqi Fan.
Emerging properties in unified multimodal pretrain-
ing. arXiv preprint arXiv:2505.14683, 2025.

our

Introducing gemini
state-of-the-art

Google.
age,
https://developers.googleblog.com/en/
introducing-gemini-2-5-flash-image/,
Accessed: 2026-01-03.

2.5 flash im-
image model.

2025.

Google.

Gemini 3 flash.

https://blog.google/
products/gemini/gemini-3-flash/, 2025. Accessed:
2026-01-03.

Google. Nano-banana: Efficient multi-subject consistent

generation. arXiv preprint, 2025.

Google. Nano banana pro.

https://blog.google/
technology/ai/nano-banana-pro/, 2025. Accessed:
2026-01-03.

Zinan Guo, Pengze Zhang, Yanze Wu, Chong Mou,
Songtao Zhao, and Qian He. Musar: Exploring multi-
subject customization from single-subject dataset via
attention routing. arXiv preprint arXiv:2505.02823,
2025.

Max Ku, Dongfu Jiang, Cong Wei, Xiang Yue, and
Wenhu Chen. Viescore: Towards explainable met-
rics for conditional image synthesis evaluation. In
Proceedings of the 62nd Annual Meeting of the Association
for Computational Linguistics (Volume 1: Long Papers),
pages 12268–12290, 2024.

13

Black Forest Labs, Stephen Batifol, Andreas Blattmann,
Frederic Boesel, Saksham Consul, Cyril Diagne, Tim
Dockhorn, Jack English, Zion English, Patrick Esser,
Sumith Kulal, Kyle Lacey, Yam Levi, Cheng Li, Do-
minik Lorenz, Jonas Müller, Dustin Podell, Robin
Rombach, Harry Saini, Axel Sauer, and Luke Smith.
Flux.1 kontext: Flow matching for in-context image
generation and editing in latent space, 2025.

Zongjian Li, Zheyuan Liu, Qihui Zhang, Bin Lin, Sheng-
hai Yuan, Zhiyuan Yan, Yang Ye, Wangbo Yu, Yuwei
Niu, and Li Yuan. Uniworld-v2: Reinforce im-
age editing with diffusion negative-aware finetun-
arXiv preprint
ing and mllm implicit feedback.
arXiv:2510.16888, 2025.

Bin Lin, Zongjian Li, Xinhua Cheng, Yuwei Niu, Yang
Ye, Xianyi He, Shenghai Yuan, Wangbo Yu, Shaodong
Wang, Yunyang Ge, et al. Uniworld: High-resolution
semantic encoders for unified visual understanding
and generation. arXiv preprint arXiv:2506.03147, 2025.

Jie Liu, Gongye Liu, Jiajun Liang, Yangguang Li, Jiaheng
Liu, Xintao Wang, Pengfei Wan, Di Zhang, and Wanli
Ouyang. Flow-grpo: Training flow matching models
via online rl. arXiv preprint arXiv:2505.05470, 2025a.

Shiyu Liu, Yucheng Han, Peng Xing, Fukun Yin, Rui
Wang, Wei Cheng, Jiaqi Liao, Yingming Wang, Hong-
hao Fu, Chunrui Han, Guopeng Li, Yuang Peng,
Quan Sun, Jingwei Wu, Yan Cai, Zheng Ge, Ranchen
Ming, Lei Xia, Xianfang Zeng, Yibo Zhu, Binxing Jiao,
Xiangyu Zhang, Gang Yu, and Daxin Jiang. Step1x-
edit: A practical framework for general image editing,
2025b.

Shiyu Liu, Yucheng Han, Peng Xing, Fukun Yin, Rui
Wang, Wei Cheng, Jiaqi Liao, Yingming Wang, Hong-
hao Fu, Chunrui Han, et al. Step1x-edit: A practical
framework for general image editing. arXiv preprint
arXiv:2504.17761, 2025c.

Ron Mokady, Amir Hertz, Kfir Aberman, Yael Pritch,
and Daniel Cohen-Or. Null-text inversion for editing
real images using guided diffusion models. In Pro-
ceedings of the IEEE/CVF conference on computer vision
and pattern recognition, pages 6038–6047, 2023.

OpenAI. Gpt-5.

https://openai.com/zh-Hans-CN/

gpt-5/, 2025. Accessed: 2026-01-03.

OpenAI. Gpt-image-1: Large-scale multimodal genera-

tion and editing. Technical Report, 2025.

Long Ouyang, Jeffrey Wu, Xu Jiang, Diogo Almeida,
Carroll L Wainwright, et al. Training language models
to follow instructions with human feedback. NeurIPS,
2022.

Yusu Qian, Eli Bocek-Rivele, Liangchen Song, Jialing
Tong, Yinfei Yang, Jiasen Lu, Wenze Hu, and Zhe
Gan. Pico-banana-400k: A large-scale dataset for text-
guided image editing, 2025.

QwenLM.

Qwen-image-edit-2509.

https:

//huggingface.co/Qwen/Qwen-Image-Edit-2509,
2025a. Accessed: 2025-11-12.

QwenLM.

Qwen-image-edit-2511.

https:

//huggingface.co/Qwen/Qwen-Image-Edit-2511,
2025b. Accessed: 2025-11-12.

Chenfei Wu, Jiahao Li, Jingren Zhou, Junyang Lin,
Kaiyuan Gao, Kun Yan, Sheng-ming Yin, Shuai Bai,
Xiao Xu, Yilei Chen, et al. Qwen-image technical
report. arXiv preprint arXiv:2508.02324, 2025b.

Chenyuan Wu, Pengfei Zheng, Ruiran Yan, Shitao Xiao,
Xin Luo, Yueze Wang, Wanli Li, Xiyan Jiang, Yexin
Liu, Junjie Zhou, Ze Liu, Ziyi Xia, Chaofan Li, Haoge
Deng, Jiahao Wang, Kun Luo, Bo Zhang, Defu Lian,
Xinlong Wang, Zhongyuan Wang, Tiejun Huang, and
Zheng Liu. Omnigen2: Exploration to advanced mul-
timodal generation, 2025c.

Shaojin Wu, Mengqi Huang, Yufeng Cheng, Wenxu
Wu, Jiahe Tian, Yiming Luo, Fei Ding, and Qian He.
Uso: Unified style and subject-driven generation via
disentangled and reward learning. arXiv preprint
arXiv:2508.18966, 2025d.

Shaojin Wu, Mengqi Huang, Wenxu Wu, Yufeng Cheng,
Fei Ding, and Qian He. Less-to-more generalization:
Unlocking more controllability by in-context genera-
tion. arXiv preprint arXiv:2504.02160, 2025e.

Shitao Xiao, Yueze Wang, Junjie Zhou, Huaying Yuan,
Xingrun Xing, Ruiran Yan, Chaofan Li, Shuting Wang,
Tiejun Huang, and Zheng Liu. Omnigen: Unified
image generation. In Proceedings of the Computer Vision
and Pattern Recognition Conference, pages 13294–13304,
2025.

Hu Ye, Jun Zhang, Sibo Liu, Xiao Han, and Wei Yang.
Ip-adapter: Text compatible image prompt adapter
for text-to-image diffusion models. arXiv preprint
arXiv:2308.06721, 2023.

Junyan Ye, Zihao Wang Dongzhi Jiang, Leqi Zhu,
Zhenghao Hu, Zilong Huang, Jun He, Zhiyuan Yan,
Jinghua Yu, Hongsheng Li, Conghui He, and Wei-
jia Li. Echo-4o: Harnessing the power of gpt-4o
synthetic images for improved image generation.
https://arxiv.org/abs/2508.09987, 2025a.

Yang Ye, Xianyi He, Zongjian Li, Bin Lin, Shenghai Yuan,
Zhiyuan Yan, Bohan Hou, and Li Yuan. Imgedit: A
unified image editing dataset and benchmark. arXiv
preprint arXiv:2505.20275, 2025b.

Lvmin Zhang, Anyi Rao, and Maneesh Agrawala.
Adding conditional control to text-to-image diffusion
models. In Proceedings of the IEEE/CVF international
conference on computer vision, pages 3836–3847, 2023.

Zechuan Zhang, Ji Xie, Yu Lu, Zongxin Yang, and Yi
Yang. In-context edit: Enabling instructional image
editing with in-context generation in large scale dif-
fusion transformer. arXiv preprint arXiv:2504.20690,
2025.

Team Seedream, Yunpeng Chen, Yu Gao, Lixue Gong,
Meng Guo, Qiushan Guo, Zhiyao Guo, Xiaoxia Hou,
Weilin Huang, Yixuan Huang, Xiaowen Jian, Huafeng
Kuang, Zhichao Lai, Fanshi Li, Liang Li, Xiaochen
Lian, Chao Liao, Liyang Liu, Wei Liu, Yanzuo Lu,
Zhengxiong Luo, Tongtong Ou, Guang Shi, Yichun
Shi, Shiqi Sun, Yu Tian, Zhi Tian, Peng Wang, Rui
Wang, Xun Wang, Ye Wang, Guofeng Wu, Jie Wu,
Wenxu Wu, Yonghui Wu, Xin Xia, Xuefeng Xiao,
Shuang Xu, Xin Yan, Ceyuan Yang, Jianchao Yang,
Zhonghua Zhai, Chenlin Zhang, Heng Zhang, Qi
Zhang, Xinyu Zhang, Yuwei Zhang, Shijia Zhao, Wen-
liang Zhao, and Wenjia Zhu. Seedream 4.0: Toward
next-generation multimodal image generation, 2025.

Jerry Sima, Eric Cheng, William Fedus, Miles
Iason Gabriel, Sand-
Brundage, Mark Chen,
hini Agarwal, Lilian Weng, et al.
Adden-
dum to gpt-4o system card: Native image capa-
bilities. https://www.semanticscholar.org/paper/
0c9b799e0dde7dcbe42f8dc61b242a0106739eba, 2024.
Accessed: 2025-10-18.

Z-Image Team. Z-image: An efficient image genera-
tion foundation model with single-stream diffusion
transformer. arXiv preprint arXiv:2511.22699, 2025.

Yuran Wang, Bohan Zeng, Chengzhuo Tong, Wenxuan
Liu, Yang Shi, Xiaochen Ma, Hao Liang, Yuanxing
Zhang, and Wentao Zhang. Scone: Bridging compo-
sition and distinction in subject-driven image genera-
tion via unified understanding-generation modeling.
arXiv preprint arXiv:2512.12675, 2025a.

Zeqing Wang, Xinyu Wei, Bairui Li, Zhen Guo, Jinrui
Zhang, Hongyang Wei, Keze Wang, and Lei Zhang.
Videoverse: How far is your t2v generator from a
world model? arXiv preprint arXiv:2510.08398, 2025b.

Hongyang Wei, Baixin Xu, Hongbo Liu, Cyrus Wu, Jie
Liu, Yi Peng, Peiyu Wang, Zexiang Liu, Jingwen He,
Yidan Xietian, et al. Skywork unipic 2.0: Building
kontext model with online rl for unified multimodal
model. arXiv preprint arXiv:2509.04548, 2025a.

Hongyang Wei, Hongbo Liu, Zidong Wang, Yi Peng,
Baixin Xu, Size Wu, Xuying Zhang, Xianglong He,
Zexiang Liu, Peiyu Wang, et al. Skywork unipic 3.0:
Unified multi-image composition via sequence mod-
eling. arXiv preprint arXiv:2601.15664, 2026.

Xinyu Wei, Kangrui Cen, Hongyang Wei, Zhen Guo,
Bairui Li, Zeqing Wang, Jinrui Zhang, and Lei
Zhang. Mico-150k: A comprehensive dataset ad-
arXiv preprint
vancing multi-image composition.
arXiv:2512.07348, 2025b.

Xinyu Wei, Jinrui Zhang, Zeqing Wang, Hongyang Wei,
Zhen Guo, and Lei Zhang. Tiif-bench: How does your
t2i model follow your instructions? arXiv preprint
arXiv:2506.02161, 2025c.

Chenfei Wu, Jiahao Li, Jingren Zhou, Junyang Lin,
Kaiyuan Gao, Kun Yan, Sheng ming Yin, Shuai Bai,
Xiao Xu, Yilei Chen, Yuxiang Chen, Zecheng Tang,
Zekai Zhang, Zhengyi Wang, An Yang, Bowen Yu,
Chen Cheng, Dayiheng Liu, Deqing Li, Hang Zhang,
Hao Meng, Hu Wei, Jingyuan Ni, Kai Chen, Kuan
Cao, Liang Peng, Lin Qu, Minggang Wu, Peng Wang,
Shuting Yu, Tingkun Wen, Wensen Feng, Xiaoxiao Xu,
Yi Wang, Yichang Zhang, Yongqiang Zhu, Yujia Wu,
Yuxuan Cai, and Zenan Liu. Qwen-image technical
report, 2025a.

14

