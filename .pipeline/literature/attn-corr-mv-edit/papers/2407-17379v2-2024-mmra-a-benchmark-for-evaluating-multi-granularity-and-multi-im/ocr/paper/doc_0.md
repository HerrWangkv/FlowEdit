4
2
0
2

g
u
A
6

]

V
C
.
s
c
[

2
v
9
7
3
7
1
.
7
0
4
2
:
v
i
X
r
a

MMRA: A Benchmark for Evaluating Multi-Granularity and Multi-Image
Relational Association Capabilities in Large Visual Language Models

Siwei Wu ,1* Kang Zhu ,3* Yu Bai ,3* Yiming Liang ,3* Yizhi Li ,1* Haoning Wu ,4

J.H. Liu

Ruibo Liu5 Xingwei Qu ,1 Xuxin Cheng ,6 Ge Zhang ,2,3† Wenhao Huang ,3† Chenghua Lin0 ,1†

Multimodal Art Projection Research Community 1University of Manchester

2University of Waterloo 301.ai

4National University of Singapore

5Dartmouth College

6Peking University

Figure 1. Overview of the MMRA benchmark. Left: image Associational Relations extended from the ConceptNet; Right: the examples
of Multi-Image Relation Association task.

Abstract

Given the remarkable success that large visual lan-
guage models (LVLMs) have achieved in image perception
tasks, the endeavor to make LVLMs perceive the world like
humans is drawing increasing attention. Current multi-
modal benchmarks primarily focus on facts or specific
topic-related knowledge contained within individual im-
ages. However, they often overlook the associative rela-
tions between multiple images, which require the identifi-
cation and analysis of similarities among entities or con-
tent present in different images. Therefore, we propose
the multi-image relation association task and a meticu-
lously curated Multi-granularity Multi-image Relational
Association (MMRA) benchmark, comprising 1,024 sam-
ples. In order to systematically and comprehensively eval-
uate current LVLMs, we establish an associational rela-
tion system among images that contain 11 subtasks (e.g,
UsageSimilarity, SubEvent, etc.) at two granularity lev-
els (i.e., “image” and “entity”) according to the rela-
tions in ConceptNet. Our experiments reveal that on the
MMRA benchmark, current multi-image LVLMs exhibit dis-
tinct advantages and disadvantages across various sub-

*Eqal authors.
†Corresonding authors.

tasks. Notably, fine-grained, entity-level multi-image per-
ception tasks pose a greater challenge for LVLMs compared
to image-level tasks. Moreover, LVLMs perform poorly on
spatial-related tasks, indicating that LVLMs still have lim-
ited spatial awareness. Additionally, our findings indicate
that while LVLMs demonstrate a strong capability to per-
ceive image details, enhancing their ability to associate in-
formation across multiple images hinges on improving the
reasoning capabilities of their language model component.
Moreover, we explored the ability of LVLMs to perceive im-
age sequences within the context of our multi-image asso-
ciation task. Our experiments show that the majority of
current LVLMs do not adequately model image sequences
during the pre-training process. All our codes and data are
released at https://github.com/Wusiwei0410/
MMRA.

1. Introduction

Multi-modal perception is a crucial factor for achiev-
ing Artificial General Intelligence (AGI) that can perceive
the world similarly to humans. Significant advancements
have been made in multi-modal perception due to the de-
velopment of Large Visual Language Models (LVLMs) [1,
3, 13, 15, 16], which have improved visual information pro-

Examples of Multi-Image Relation AssociationAssociational Relations between ImagesEnvironmentLayoutObservationAngleSimilarEventSubEventRelativePositionNearSameEntityMentalitySimilarityAppearanceSimilarityUsageSimilaritySimilarMaterialThose images all depict outdoor scenes The bench and the tree made of same materialThey all show a same event “people sitting”…Entity LevelImage Level 
 
 
 
 
 
cessing through diverse visual encoders and bridging the
gap between text and image modalities by alignment tech-
niques. Consequently, there is growing interest in system-
atically and comprehensively defining a benchmark to as-
sess the performance of LVLMs and guide future develop-
ment in this field. The capabilities of LVLMs in associating
multi-image relations can more intuitively and systemati-
cally reveal potential shortcomings in VLMs when it comes
to multi-image perception tasks. (i.e., if LVLMs struggle
to determine the spatial relations within images, they are
likely to encounter difficulties in accurately perceiving spa-
tial information when interpreting multiple images). How-
ever, the current multi-modal benchmarks [24, 30, 31] fo-
cus on asking questions within a single image, while the
evaluation of LVLMs’ multi-image association ability (e.g.,
“those images all depict outdoor scenes” as shown in Fig 1)
is overlooked.

There is no comprehensive multi-image benchmark sys-
tematically defining the association relations among mul-
tiple images to guide the development of multi-image
models. On the one hand, current multi-image bench-
marks [27,29,33] only focus on monotonous forms of tasks
which ask questions about objective facts among pictures
like TextVQA [24] (e.g., how many gloves are there in all
pictures), or retrieve similar images in a specific domain
such as SciMMIR [29]. All of these benchmarks over-
look the potential connections between images (for exam-
ple, both images contain objects that are made of wood),
which could directly reveal the shortcomings of LVLMs
from different perspectives. On the other hand, mining
relations among multiple images at different granularities
(i.e., entity level and image level) and across different top-
ics (e.g., the spatial relation and temporal relation between
images) present varying degrees of difficulty, and current
multi-image benchmarks have not specifically categorized
the tasks based on these distinctions. Although, in the field
of Natural Language Processing (NLP), numerous similar
works explore the potential relations between textual events
or entities [4,6,11,14,34], those textual event relations can-
not be directly applied to defining the relation among im-
ages.

To explore the multi-image perception capabilities of
LVLMs, we propose a multi-image relation association
task, which requires LVLMs to discern the potential rela-
tions between two images (for instance, recognizing that
the car and the knife, each present in different images,
are both made of iron). We manually curate a Multi-
granularity Multi-image Relational Association (MMRA)
benchmark, evaluating the multi-image perception capabil-
ities of LVLMs. Based on the relations in ConceptNet and
observations of potential connections between images, we
define an associational relation system, which consists of
6 subtasks at the entity-level granularity (i.e., RelativePo-

sition, NearSameEntity, MentalitySimilarity, AppearanceS-
imilarity, SimilarMaterial and UsageSimilarity) and 5 sub-
tasks at the image-level granularity (i.e., Layout, Envi-
ronments, SimilarEvent, SubEvent and ObservationAngle)
across from different perspectives of mining relation be-
tween images (outline in Fig 1). Specifically, we select
a subset of the images in LLaVA-665k-multi dataset and
employ 5 annotators to manually label 1,024 image pairs
with questions and answers on the selected data. Besides,
to eliminate the answer leakage within the text of the ques-
tion and its options, we manually remove the content in the
question and option, which could make LLMs and VLMs
directly infer the answer to the question without analyzing
the accompanying images.

To explore how the content captured by visual mod-
ules in images affects the multi-image perception capa-
bilities of current LVLMs, we employ the LLaVa-Next-
110B model to generate detailed descriptions of the im-
ages. We then evaluate both LVLMs and LLMs using our
MMRA benchmark across four distinct input configura-
tions: Image+Question (IQ), Description+Question (DQ),
Image+Description+Question (IDQ), and Question Only
(QO). We present our key insights as follows:

1. Based on the results of the IQ and QO setting, we
found that closed-source models like GPT-4o, GPT-
4v, and Gemini-Flash outperformed all open-source
models. In particular, GPT-4o achieved state-of-the-
art (SOTA) performance in the overall evaluation. Ad-
ditionally, different models exhibited significant per-
formance variations across different subtasks of our
benchmark. Some open-source models even surpassed
GPT-4 in certain subtasks.

2. Notably, compared to entity-level tasks, models gener-
ally perform better on image-level tasks, and their per-
formance tends to be relatively poor in tasks related
to spatial awareness. It indicates that current LVLMs
have weak fine-grained multi-image association capa-
bilities and are not proficient in handling spatial per-
ception tasks.

3. For image-level tasks, incorporating image descrip-
tions significantly boosts the performance of LLMs,
In
placing them just below GPT-4o and GPT-4v.
contrast, the performance of LVLMs shows no no-
table improvement with the addition of image descrip-
tions. This indicates that the image-level capability of
LVLMs mainly relies on the image content perception
ability, and the current LVLMs are limited by the rea-
soning ability of their language module.

4. Based on our MMRA benchmark, we also exam-
ined the multi-image sequence perception capabili-
ties of LVLMs by altering the order of input image
pairs. With the exception of Idefics2, most open-

source LVLMs scored relatively low overall, suggest-
ing that they inadequately address the modeling of im-
age sequences during the pre-training phase.

These findings highlight

the limitations of current
LVLMs in comprehending multi-image scenarios. They un-
derscore the complex perceptual demands at the entity level
and reveal that the requirements for visual modules diverge
when associating multiple images at both the entity and im-
age levels.

2. Dataset Curation

2.1. Image Pair Selection

Given that most tasks in the MMRA benchmark require
a specific relationship between paired images, we use the
semantic similarity of image captions to identify and select
image pairs with relatively higher relevance. This aims to
reduce the complexity of annotation. To be specific, we ran-
domly chose the images in the LLaVA-665k-multi to form
an image pair. We then utilize the SentenceBERT [19] to
calculate the semantic similarity to filter the image pair with
a score below 0.5. Finally, we obtained 3,403 image pairs
for annotation.

2.2. Subtask Definition

As shown in the Fig 7 of Appendix C, based on the per-
spective of humans observing images, we divide our tasks
into two granularity levels (i.e., entity and the whole im-
age). Because the ConceptNet comprehensively defines the
relations among different textual event and entity, most of
our subtasks, both at entity level and image level, are ex-
tended from the relations in ConceptNet. Additionally, we
have also designed some subtasks from a visual perspective
(i.e., Layout and ObservationAngle).

Entity level. We primarily consider the mental state, ap-
pearance, and location information of different objects in
the images, as well as the psychological characteristics of
individual creatures.

• RelativePosition (RP): The ’AtLocation’ is an impor-
tant relation in ConceptNet to express A is the inher-
ent location of B. As for the entity in two images, we
extend this relation into the subtask which judges the
relative position of entities in the image. For example,
we would ask LVLMs to judge which two entities, re-
spectively in different images, have the same relative
position (e.g., all at the upper left of images).

• NearSameEntity (NSE): The relation ’LocatedNear’
in ConceptNet expresses “A and B are typically found
near each other”. Based on it, we design a subtask,

’NearSameEntity’, which requires LVLMs to deter-
mine whether there are entities, respectively in differ-
ent images, near the same object.

• MentalitySimilarity (MS): ’HasProperty’ in Con-
ceptNet is a relation that describes the characteristics
of an entity. We think the emotional property ex-
pressed by the images could directly affect humans.
Thus, we extend this relation to a subtask that requires
LVLMs to determine whether the creatures in two im-
ages have similar emotions, attitudes, or feelings (e.g.,
happy, excited, serious, surprised, etc.).

• AppearanceSimilarity (AS): The physical character-
istics of the entity are also an important factor. So we
design a subtask that is also relevant to ’HasProperty’
and that requires LVLMs to determine whether two im-
ages have entities that are physically similar in appear-
ance (e.g., the shape and color of objects, the body and
hairstyle of humans).

• SimilarMaterial (SM): The relation ’MadeOf’ in
ConceptNet expresses ’A is made of B’. Therefore, we
design the subtask ’SimilarMaterial’ which requires
LVLMs to judge whether there are entities, respec-
tively in different images, with the same production
materials.

• UsageSimilarity (US): Apart from the aforemen-
tioned aspects, we have also devised a subtask that re-
quires LVLMs to discern whether the entities, respec-
tively in two images, have the same usage according
to the ConceptNet’s relation ’UsedFor’ which express
’the purpose of A is B’.

Image level. We primarily consider the correlation be-
tween the events expressed by the whole image as well as
the overall spatial structural similarities of different images.

• Layout (LO): At the image granularity, we regard the
layout of the image as a representation of the rela-
tion “AtLocation”. We design a subtask that requires
the LVLMs to determine whether there are similari-
ties in layout between images according to the relation
’NearBy’.

• Environment (Env): From the visual perspective, the
environment of the image is also an important content
that humans tend to notice (e.g., both images depict the
streets of a European country with a Gothic architec-
tural style). So, we design a subtask that lets LVLMs
judge if the environments in those images are similar
according to the relation ’AtLocation’.

• SimilarEvent (SimE): Excepting the ’SubEvent’ rela-
tion in ConceptNet, the similar event is also a crucial
factor. So we devise a subtask to evaluate the LVLMs’
capability to find the same event that happened in the
given two images.

Figure 2. The process of annotation.

• SubEvent (SubE): The temporary relation is an im-
portant connection between two images. Therefore,
we extend the relation ’SubEvent’ to a subtask that re-
quires LVLMs to determine whether the two images
describe events that occurred at the same scene in two
consecutive moments.

• ObservationAngle (OA): In addition to the layout of
the images, we create a subtask for the model to de-
termine whether one of the images is a close-up, an
inside shot, or a different parallel angle shot of another
image for the sake of comprehensively exploring the
view perception ability of LVLMs according to the re-
lation ’LocatedNear’.

2.3. Data Annotation

We hired four postgraduate students specializing in mul-
timodal research to annotate data. Each student was as-
signed 2-3 tasks.

Annotation Process. As shown in Fig 2, each annotator is
provided with two images and a certain subtask (i.e., Envi-
ronment). Their responsibility is to determine whether they
could design a question based on the given task for the im-
age pair. If the image pair meets the task requirements, they
proceed to annotate a question, and options (either multiple-
choice or true/false) for that pair. The annotator terminates
annotating a task once they reach a predetermined number
of labelled samples (i.e., 90) or once all the image pairs for
that task have been annotated.

Quality Control. We also conducted cross-validation on
the annotated data. Specifically, each annotator reviews 2-
3 tasks labeled by their peers.
If any annotated samples
don’t meet the task requirements or if the answers derived

Figure 3. The number and ratio of each subtask in our MMRA
benchmark. The integers in the graph represent the number of
samples in each task, while the percentages in parentheses indicate
the proportion of each task in the entire benchmark.

from the images and options don’t match the correct an-
swer, those samples are removed. Additionally, we ensure
that the answers to all questions cannot be directly inferred
from the text alone (i.e., the question and options). Qual-
ity control is concluded once all annotators agree that their
verified portion satisfies the specified requirements.

Data Statistics As shown in Fig 3, we obtain a total of
1,024 annotated samples. To maintain the balance of sam-
ples of the subtasks, we endeavored to maintain that the
number of samples for all tasks is around 90. The Obser-
vationAngle task has the highest proportion in the entire
benchmark, with a total of 126 samples (12.28%). Due to
the difficulty of labeling in the NearSameEntity task, we re-
moved some samples with inconsistent opinions from dif-
ferent annotators during the quality control process and this
subtask only has 65 samples.

2.4. Elimination of Answer Leakage from Questions

and Options

When designing multiple-choice options at the entity
level, we need to identify potential entities that could be
regarded as the correct answer to the question and provide
justifications. For example, as illustrated in Fig 1, ’both tree
and bench are made of wood’ can be the answer to the Sim-
ilarMaterial subtask. However, language models can some-
times deduce the correct answer simply by analyzing the
textual content in options. Additionally, annotators often
unconsciously label the correct answer with greater detail
and specificity, and the language model towards choosing
these more detailed options.

To eliminate these biases, we optimize the questions

Image PairGiven SubTaskEnvironmentA.Those images all depict outdoor park scenes (golden answer) B. Those images all depict a harbor scenes C. Those images all depict a event happenedin stadiumD. Those images all depict scenes of bedroomDropping the sampleQ: Are those pictures similar in environment?ObservationAngle126 (12.28%)UsageSimilarity100(9.65%)SimilarMaterial106 (10.33%)SubEvent100(9.74%)Environment90(8.77%)Layout    90(8.77%)AppearanceSimilarity90(8.77%)SimilarEvent90(8.77%)MentalitySimilarity89 (8.67%)RelativePosition81(7.90%)NearSameEntity63(6.34%)description of the image in the MMRA benchmark.

Image + Question (IQ).
the image pair and question in the prompt.

In this setting, we just include

Description + Question (DQ). To investigate the impact
of the image caption capability of LVLMs on the perception
of multiple images, we include a detailed description of the
image pair and question in the prompt.

Image + Description + Question (IDQ). Besides, we
also include the image pair, its description, and question in
the prompt to compensate for the content of the image that
cannot be described in the text.

Question Only (QO). For the sake of inspecting whether
the answer to the questions in our benchmark is leaked in
the textual information of options and questions, we only
input the question to let LVLMs answer.

3.2. Baselines

As shown in Tab 1, we evaluated our benchmark on
both mainstream closed-source and open-source large mod-
els. Regarding close-source LVLMs, we choose OpenAI’s
GPT4o and GPT4v, as well as Google’s Gemini-Flash.
As for the open-source LVLMs, we mainly evaluate those
supporting multi-image inputs (i.e., Idefics2 , Qwen-VL-
Chat, Phi3v, Mantis-Idefics2). Besides, we also assess the
open-source LLMs (i.e., LLaMA, Qwen1.5-Chat, Qwen2-
Chat) under the text-only input setting.

3.3. Evaluation Protocol

Prompt. As for each task, we all design a prompt to
make LVLMs directly generate textual format answers to
the question. Except including the content described in the
section 3.1, we let LVLMs generate the ’A’, ’B’, ’C’ or ’D’
for the choice questions, and ’Yes’ or ’No’ for the T/F ques-
tions. Besides, we also add the options to the prompt. As
for further details about our prompt design, please refer to
the Tab 5 in Appendix B.

Answer Matching and Metric. Because the golden an-
swer in our benchmark is in the format of option id (i.e., ’A’,
’B’, ’C’ and ’D’) or judgment (i.e., ’Yes’ or ’No’), we de-
sign a rule to match the response of LVLMs with the golden
answer. Finally, we use the accuracy of the matching results
as the score of those models. Please refer to the Appendix A
for the details of our designed matching rule.

Figure 4. Comparing results before and after textual answer leak-
age elimination.

and options for subtasks where the language model scores
higher than the expected accuracy by randomly answer-
ing the question. For instance, the expected accuracy for
true/false questions is 50%, and for multiple-choice ques-
tions with four options, it is 25%.

We refine the options and questions for four subtasks
(i.e., UsageSimilarity, Environment, MadeOf, and Appear-
anceSimilarity), because language models exhibit relatively
higher performance on them. As shown in Fig 4, we pre-
sented the accuracy changes of the Yi-1.5-9B model before
and after answer leakage removal. We have significantly
reduced the leakage of answers in the question and option
texts. The performances on these subtasks, when using the
refined benchmark, are close to the expected random accu-
racy rates for their respective task types.

For the UsageSimilarity subtask, the performance of lan-
guage models remains significantly higher than random ex-
pectations. We hypothesize that this is because mining the
similarity in usage between two entities, a type of gen-
eral commonsense knowledge, relies heavily on the lan-
guage model’s inference capabilities. Additionally, the cur-
rent commonsense reasoning capabilities of language mod-
els make them adept at identifying subtle differences among
the options.

3. Experiment

3.1. Experiments Setting

To explore the impact of LVLM’s image-captioning abil-
ity on its multi-image perception, we design four input set-
tings: Image + Question, Description + Question, Image
+ Description + Question and Question Only. Specifically,
we use the LLaVA-NeXT-100B to obtain a detailed textual

EnvironmentSimilarMaterialUsageSimilarityAppearanceSimilarity0102030405060AccuracyRaw ResultsRemoving Answer LeakageModel

Pre-training Data

Supporting Input

Parameters

GPT4o&GPT4v

Gemini-Flash

Idefics2

Qwen-VL-Chat

/

/

Internet Crawled Data (Wikipedia and
OBELICS), Public Multimodal Dataset,
LAION-COCO,
IDL,
Rendered-text, WebSight

PDFA (en),

Text, Multi Images, Audio

Text, Multi Images, Audio, Video

Text, Multi Images

LAION-en, LAION-zh,
LAION-COCO,
CC12M, CC3M, SBU, COCO Caption

In-house Data,
Coyo,

DataComp,

Phi3v

/

Mantis-Idefics2

Mantis-Instruction dataset

LLaMA-3

/

Qwen1.5&Qwen2

Internet Crawled Data

Yi-Chat&Yi-1.5-Chat Web Documents from Common Crawl

Text, Multi Images

Text, Multi Images, Video

Text, Multi Images

Text Only

8B, 70B

Text Only

7B, 32B, 72B

Text Only

9B, 43B

/

/

8B

8B

8B

8B

Table 1. The pre-training information and supporting input of the baselines. ” ” refers to non-public or not fully public data.

Setting Model

Overall

RP

US

Entity Level
SM
MS

AS

NSE

Env

LO

Image Level
SimE

SubE

OA

IQ

QO

GPT4o
GPT4v
Gemini-Pro
Gemini-Flash
Idefics2
Mantis-Idefics2
Phi3v
Qwen-VL-Chat

LLaMA-3-8B-Instruct
LLaMA-3-70B-Instruct
Qwen1.5-32B-Chat
Qwen1.5-72B-Chat
Qwen2-7B-Chat
Qwen2-72B-Chat
Yi-1.5-9B-Chat
Yi-34B-Chat
Yi-1.5-34B-Chat

67.29
66.63
65.01
60.33
56.93
57.59
51.75
47.45

31.76
23.66
32.36
37.11
40.43
38.97
41.68
41.57
26.78

45.68
38.75
48.15
34.56
37.04
35.80
48.15
37.04

34.57
38.27
39.51
33.33
43.21
35.80
44.44
34.57
25.93

66.67
70.71
67.68
66.66
65.66
62.63
64.65
58.59

62.63
60.61
64.65
63.64
65.66
64.65
60.61
51.52
63.64

65.17
60.67
69.66
70.78
69.66
68.54
62.92
68.54

24.72
12.36
11.24
51.69
50.56
46.07
46.07
47.19
39.33

44.34
44.76
47.17
25.47
28.30
41.51
47.17
34.91

34.91
26.42
40.57
33.96
30.19
45.28
43.40
37.74
43.40

68.89
71.11
67.78
68.88
44.44
52.22
61.11
48.89

32.22
6.67
36.67
41.11
42.22
46.67
58.89
55.56
11.11

63.49
51.61
56.92
53.84
53.97
41.27
46.03
41.27

42.86
34.92
49.21
34.92
42.86
39.68
30.16
26.98
36.51

88.89
87.77
82.22
83.33
87.78
82.22
86.67
73.33

28.89
35.56
33.33
28.89
35.56
27.78
26.67
25.56
26.67

47.78
64.44
54.44
60.00
36.67
20.00
34.44
33.33

31.11
31.11
31.11
31.11
31.11
31.11
31.11
45.56
20.00

77.78
78.89
60.00
48.88
72.22
74.44
56.67
61.11

31.11
6.67
42.22
50.00
52.22
48.89
40.00
48.89
5.56

97.00
92.00
82.00
93.00
88.00
91.00
51.00
50.00

6.00
0.00
0.00
50.00
50.00
44.00
50.00
49.00
7.00

70.75
66.04
73.02
57.14
45.24
56.35
20.63
23.02

25.40
14.29
17.46
0.00
11.91
7.14
26.98
32.54
17.46

Table 2. The main results of current LVMLs and LLMs on our MMRA benchmark. The IQ and QO represent the Image+Question input
and Question Only input, respectively.

4. Result Analysis

4.1. Overall Analysis

As shown in Table 2, when inputting all question and
image pairs (Image+Question setting),
the close-source
model(i.e., GPT-4v, GPT-4o, Gemini-Pro, and Gemini-
Flash) achieves the best performance on our MMRA bench-
mark, with overall accuracy surpassing 60%. In contrast,
the overall performance of other open-source multi-image
LVLMs ranges from 50% to 60%, with the exception of
Qwen-VL-Chat whose score is only 47.45%.

across different subtasks, their average performance at the
entity level is generally lower than at the image level. The
LVLMs’ performance is notably high for the Environment
and SubEvent subtasks, with most of LVLMs scoring over
80%. This may be because these subtasks primarily require
abstract image-caption information, which the LVLMs have
learned during their pre-training phase.

It is worth mentioning that subtasks related to spatial
perception (i.e., RelativePosition, NearSameEntity, Layout,
and ObservationAngle) remain challenging for LVLMs, as
most models achieve accuracy below 50% for these sub-
tasks.

Although LVLMs demonstrate varying performances

For the LLMs, both the question and the options are

Figure 5. The relative improvement of LVLMs on MMRA benchmark.

incorporated as inputs to evaluate them on the benchmark
(i.e., Question Only setting). The performance of LLMs on
the ’UsageSimilarity’ task consistently exceeds 60%, which
is comparable to the performance of multi-image LVLMs.
This suggests that a significant portion of the reasoning re-
quired for the ’UsageSimilarity’ subtasks relies on com-
monsense knowledge inherent in the language model com-
ponent of LVLMs.

Additionally, at the question-only (QO) setting, we ob-
serve that all models, regardless of series or parameter size,
demonstrate very similar performance across each task.
This consistency indicates that our benchmark effectively
mitigates textual information leakage and those subtasks
rely on visual information for accurately answering.

4.2. Impact of Image Input

As shown in Table 2, when provided with both im-
age pairs and questions (i.e., the Image+Question setting),
multi-image LVLMs demonstrate significantly better per-
formance compared to LLMs under the QO setting (i.e.,
Question Only). To highlight the performance improvement
of LVLMs due to image input across various tasks, we cal-
culate the average performance of all LLMs on each task
as a baseline. By comparing this baseline with the perfor-
mance of LVLMs, we can quantify the actual enhancement
brought about by incorporating images.

As shown in the Fig 5, compared to the entity level, the
relative improvement at the image level is better, which also
indirectly confirms that the entity-level multi-image relation
association task requires the model to be able to perceive
more image details (the relative improvement at the entity
level is around 0.1, while that of the image level is around

0.3). At the entity level, while the overall performance on
the MentalitySimilarity subtask is comparable to other sub-
tasks, the improvement attributed to the inclusion of im-
ages is the most significant. This suggests that the current
LVLMs have developed a robust capacity to perceive mental
states during pre-training. As a result, multi-image LVLMs
can effectively harness the information in images to ana-
lyze the relation between multiple images in the context of
individuals’ mental states. This observation offers valuable
insight into enhancing current LVLMs. The challenge re-
lated to fine-grained multi-image relation association tasks
stems from the fact that current multi-image LVLMs do not
optimally utilize the detailed information within images. In-
stead, they tend to rely more on the language model com-
ponent to process the textual information in the questions.

4.3. Impact of Image Descriptions

The key to improving LVLMs’ ability to mine asso-
ciational relations between multiple images lies in en-
hancing the model’s fine-grained perception capabili-
ties. We use the LLaVA-NeXT-100B to obtain the image
caption and input it as the extra information. The results
of DQ and IDQ settings are presented in the Tab 3. Under
the DQ setting, with the combination of descriptions of im-
age pair, all the LLMs’ performance is highly improved,
and the overall result of Qwen2-72B-Chat surpasses the
Gemini-Flash and is second only to GPT-4v, GPT-4o, and
Gemini-Pro. This also demonstrates that the multi-image
understanding capability of LVLMs mainly stems from the
content that they precept from images. As for the DQ set-
ting, after including image descriptions, the performance of
LVLMs doesn’t change significantly. This suggests that the

RPUSMSSMASNSE-0.10.10.20.35Entity LevelEnvLOSmiESubEOA-0.10.10.30.50.7Image LevelGPT-4oGPT-4VIdefics2Qwen-VL-ChatPhi3vMantis-Idefics2Setting Model

Overall

RP

US

Entity Level
SM
MS

AS

NSE

Env

LO

Image Level
SimE

SubE

OA

DQ

IDQ

LLaMA-3-8B-Instruct
LLaMA-3-70B-Instruct
Qwen1.5-32B-Chat
Qwen1.5-72B-Chat
Qwen2-7B-Chat
Qwen2-72B-Chat

Idefics2
Qwen-vl-chat
Phi3v
Mantis-Idefics2

54.42
35.86
59.52
60.88
54.06
62.17

56.35
43.76
53.72
55.93

46.67
58.89
66.67
51.11
32.22
64.44

39.51
27.16
43.21
35.80

60.61
67.68
67.68
69.70
64.65
66.67

63.64
51.52
62.63
62.63

46.91
40.74
40.74
45.68
39.51
49.38

75.28
57.30
73.03
71.91

77.78
88.89
86.67
84.44
85.56
92.22

24.53
34.91
41.51
29.25

29.25
37.74
37.74
41.51
32.08
47.17

46.67
44.44
55.56
48.89

57.14
41.27
53.97
60.32
60.32
63.49

57.14
49.21
55.56
42.86

47.62
57.14
43.65
56.35
30.16
55.56

88.89
62.22
87.78
85.56

57.30
0.00
59.62
75.28
58.00
69.66

33.33
30.00
40.00
21.11

57.78
5.56
67.42
48.89
61.80
50.00

68.89
67.78
62.22
75.56

62.22
5.56
73.33
74.44
48.89
72.22

82.00
50.00
54.00
82.00

51.00
0.00
52.00
56.00
68.89
51.00

45.24
17.46
26.98
55.56

Table 3. The results of DQ and IDQ setting on our MMRA benchmark.

image descriptions obtained by LLaVA-NeXT-100B over-
lap with the content perceived by LVLMs themselves. Fur-
thermore, it also indicates that the bottleneck in enhancing
the multi-image perception capabilities of LVLMs is the
reasoning ability of the language model.

Model

Overall

RP

SM

NSE

OA

Idefics2
Mantis
Phi3v
Qwen-VL

59.94
0.00
33.20
0.63

65.43
0.00
41.98
0.00

78.30
0.00
47.17
0.94

82.54
0.00
31.75
1.59

13.49
0.00
11.90
0.00

Different tasks have varying requirements for the visual
or textual components of the LVLMs. As for the im-
age level task, the LVLMs’ performance is not obviously
changed at IDQ setting, while the LLMs’ results are close
to that of VLMs with the input of images’ descriptions.
It demonstrates that the multi-image perception at the im-
age level relies on the visual module of LVLMs. With
regard to the tasks at the entity level, in the IDQ setting,
the performance of LVLMs varied the most on the Mental-
itySimilarity (MS) task, even surpassing GPT-4v and GPT-
4o. This indicates that associating the relations of mental
states among creatures in multiple images requires highly
advanced capabilities from both the language model to pro-
cess the information obtained from the image.

Table 4. The results of the Sequence Perception task result.

we introduced a new option, “All of the above options are
incorrect” as the correct choice. We then evaluated the per-
formance of LVLMs on these subtasks.

As illustrated in Table 4, we present the accuracy met-
rics of various LVLMs. Idefics2 demonstrates commend-
able image sequence perception, achieving an overall score
close to 60%. In contrast, most current LVLMs exhibit in-
adequate image sequence perception abilities, with overall
scores below 35%. This discrepancy suggests that current
open-source LVLMs have not adequately addressed image
sequence tasks during their pre-training processes.

4.4. Image Sequence Perception Ability

4.5. Error Analysis

Understanding the sequential order of images is crucial
for interpreting the relations between multiple images. The
ability of a model to comprehend image sequences is essen-
tial for tackling complex multi-image tasks, such as sorting
images. In certain subtasks of the MMRA Benchmark, the
sequence of input images can influence the response to the
associated questions. For instance, in the SimilarMaterial
subtask, some options describe entities present in both im-
age1 and image2. Altering the sequence of these input im-
ages could lead to a scenario where a correct answer is no
longer available.

To examine the ability to perceive image sequences, we
adjusted the input image sequence for four specific sub-
tasks: Relative Position, Similar Material, Near Similar En-
tity, and Observation Angle. Each subtask has options that
are directly related to the image sequence. Additionally,

To better analyze the shortcomings of LVLMs, we ex-
amined instances where GPT-4o made errors on relatively
challenging subtasks such as RelativePosition, MadeOf,
NearSameEntity, and Layout.

As presented in Fig 6, LVLMs often select entities that
do not appear in the image when answering fine-grained
questions. For example, for subtasks like ’RelativePosition’
and ’NearSameEntity’, LVLMs sometimes choose options
featuring entities that are not present in the image (e.g., beer
and tray).

We believe this issue arises because VLMs primarily de-
pend on the reasoning capabilities of the language model.
The textual relations in the options can significantly inter-
fere with the LVLMs’ judgments, leading them to overlook
the visual input, particularly for fine-detailed questions.

In scenarios where neither image contains the correct an-

Figure 6. The error analysis of GPT4o on our MMRA benchmark.

swer for the subtask, we introduced an alternative option to
express there is no association between two images, such as
’there are no entities of the same material in fig1 and fig2’.
When LVLMs cannot identify the correct answer, they tend
to select this option, suggesting no connection between the
two images.

Regarding the ’Layout’ subtask, it appears that current
LVLMs have a limited ability to grasp the key elements
within images. They sometimes fail to determine whether
both images prominently feature a main entity.

5. Related Work

Large Visual Language Models. With the emergence of
Large Language Models(LLMs), researchers have applied
it to the multimodal perception field. In recent years, more
and more Large Visual Language Models (LVLMs) have
achieved excellent success in combining vision knowledge
with language on single-image tasks. BLIP2 [13] uses a
Q-Former to align the visual knowledge with the textual in-
formation during the pre-training phase. LLaVA [16] is pre-
trained on the GPT-4 generated multimodal language-image

Options: A.shutter in figure one and window in figure twoB.hinge in figure one and baby bird in figure twoC.doorframe in figure one and the marks left by a impact in figure twoD.doorframe in figure one and string in figure twodoorframebird’s markRelativePositionOptions: A.doorknob in fig1 and microwave door frame in fig2B.the surf in fig1 and the bus in fig2C.there are no entities of the same material in fig1 and fig2D.the surf in fig1 and the road surface in fig2bird’s markSimilarMaterialOptions: A.spoon in figure one and folk in figure twoB.wine in figure one and cup in figure twoC.beer cap in figure one and tray in figure twoD.beer in figure one and tray in figure twoNearSameEntityOptions: A.the distribution of entities in the pictures follows a similar pattern or arrangementB.there is no obvious relation between the pictures in terms of layout.C.each picture has a prominent entityLayoutpersonpersontraybeer capQuestion: Which two entities in Fig1 and Fig2 are in the same relative position within the images?QA_type: Choice QAGoldenanswer: C            GPT4O’sanswer: DQuestion: Which two entities, respectively in Fig1 and Fig2, are made of the same material?QA_type: Choice QAGoldenanswer: C             GPT4O’sanswer: DQuestion: Which two entities, respectively in Fig1 and Fig2, near oradjacenttoa same object?QA_type: Choice QAGoldenanswer: C  GPT4O’sanswer: DQuestion: What are the similarities between these two pictures in terms of structure and layout?QA_type: Choice QAGoldenanswer: C  GPT4O’sanswer: Ainstruction-following data and uses a projection to fuse the
vision module and the LM. LLaVA-Next [15] improves the
single-image performance with a cost of an increasing num-
ber of image tokens. Based on the framework LLaVA mode,
QwenVL [3], CogVLM [28], and Yi-VL [1] all achieve sig-
nificant success through a huge number of pre-training data.
Those LVLMs all demonstrate exceptional reasoning ability
on single image tasks, such as TextVQA [24], VQAV2 [7],
MMBench [30], GQA [8], etc. Although Fuyu-8B1, Kos-
mos2 [17], and Flamingo [2] support the interleaved image-
text input, they don’t optimize in the multi-image reasoning.

Multi-Image Perception Model and Task. Currently,
some researchers have realized the importance of the multi-
image ability of LVLMs. Excepting Kosmos2, Fuyu and
Flamingo, There are some models which support input
multi images (e.g. Mantis, Idefic2, Phi3v and Mantis-
Idefic2 [10, 12, 18, 26]). Besides, the Emu2 [26] is the gen-
erative multimodal model that supports the interleaved text-
image inputs. And the video understanding models [20, 32]
also have the multi-image perception ability and the Video-
LLaMA [32] also support the multi-image inputs, but it
is relatively worse than the VLMs. Meanwhile, there is
also a lack of comprehensive and systematic evaluation of
multi-image LVLMs. The difference description is the first
task and researchers have developed many datasets, such as
Spot-the-Diff and Birds-to-Words [9], etc. However, they
are all generative tasks. Recently, the MuirBench [27] and
the multi-image under standing benchmark [33] focus on
evaluating the LVLMs’ ability, but they don’t systematically
define the relation among images in real-life scenario.

Commonsense Reasoning. During the previous research
in NLP, there are numerous works for commonsense reason-
ing [4, 6, 11, 34] and would use many pre-defined common-
sense knowledge (i.e., Knowledge Graph [21,23,25]). Such
as the Abductive Commonsense Reasoning task using real-
world commonsense reasoning to infer the most plausible
explanation between two events. Moral Stories [5] is to gen-
erate the next event under different norm restrictions. In or-
der to help address those commonsense reasoning tasks, re-
searchers define some Knowledge Graph (KG), which pre-
served knowledge in triplet format (i.e., <Head, Relation,
Tail>). The ConceptNet [25] and ATOMIC [21] are Com-
monsense Knowledge Graphs (CSKGs) where they define
numerous relations between event node and entity node.
The current multi-image benchmarks [27, 33] don’t define
the relation system among images. Although VCD [22]
uses the knowledge system in ConceptNet to mine the po-
tential knowledge in a single image, it cannot directly apply
to the multi-image setting. In this work, we will define a

1https://www.adept.ai/blog/fuyu-8b

relation system among different images and curate a bench-
mark.

6. Conclusion

The multi-image perception capabilities of LVLMs are
often overlooked.
To comprehensively and systemati-
cally assess these capabilities, we establish a relational
system among images based on the knowledge relations
in ConceptNet and manually annotate a multi-granularity,
multi-image relation association benchmark (MMRA). This
benchmark consists of 11 subtasks, divided into image
and entity levels. During the curation phase, we carefully
consider and mitigate the risk of answer leakage in the
questions and options. We refine the benchmark and de-
sign experiments to demonstrate that we have largely ad-
dressed the issue of answer leakage. Our evaluation of cur-
rent multi-image LVLMs on this benchmark reveals signifi-
cant shortcomings, particularly in fine-grained (entity-level)
and spatial perception subtasks. Compared the results of
Image+Description+Question setting with Image+Question
setting, our experiments highlight that these models lack ro-
bust image detail perception capabilities.

References

[1] 01. AI, :, Alex Young, Bei Chen, Chao Li, Chengen Huang,
Ge Zhang, Guanwei Zhang, Heng Li, Jiangcheng Zhu, Jian-
qun Chen, Jing Chang, Kaidong Yu, Peng Liu, Qiang Liu,
Shawn Yue, Senbin Yang, Shiming Yang, Tao Yu, Wen
Xie, Wenhao Huang, Xiaohui Hu, Xiaoyi Ren, Xinyao Niu,
Pengcheng Nie, Yuchi Xu, Yudong Liu, Yue Wang, Yuxuan
Cai, Zhenyu Gu, Zhiyuan Liu, and Zonghong Dai. Yi: Open
foundation models by 01.ai, 2024. 1, 10

[2] Jean-Baptiste Alayrac, Jeff Donahue, Pauline Luc, Antoine
Miech, Iain Barr, Yana Hasson, Karel Lenc, Arthur Men-
sch, Katherine Millican, Malcolm Reynolds, et al. Flamingo:
a visual language model for few-shot learning. Advances
in neural information processing systems, 35:23716–23736,
2022. 10

[3] Jinze Bai, Shuai Bai, Shusheng Yang, Shijie Wang, Sinan
Tan, Peng Wang, Junyang Lin, Chang Zhou, and Jingren
Zhou. Qwen-vl: A frontier large vision-language model with
versatile abilities. arXiv preprint arXiv:2308.12966, 2023. 1,
10

[4] Li Du, Xiao Ding, Kai Xiong, Ting Liu, and Bing Qin. e-
care: a new dataset for exploring explainable causal reason-
ing. In Smaranda Muresan, Preslav Nakov, and Aline Villav-
icencio, editors, Proceedings of the 60th Annual Meeting of
the Association for Computational Linguistics (Volume 1:
Long Papers), ACL 2022, Dublin, Ireland, May 22-27, 2022,
pages 432–446. Association for Computational Linguistics,
2022. 2, 10

[5] Denis Emelin, Ronan Le Bras, Jena D. Hwang, Maxwell
Forbes, and Yejin Choi. Moral stories: Situated reasoning
about norms, intents, actions, and their consequences.
In
Marie-Francine Moens, Xuanjing Huang, Lucia Specia, and

Scott Wen-tau Yih, editors, Proceedings of the 2021 Confer-
ence on Empirical Methods in Natural Language Process-
ing, EMNLP 2021, Virtual Event / Punta Cana, Dominican
Republic, 7-11 November, 2021, pages 698–718. Association
for Computational Linguistics, 2021. 10

[6] Silin Gao, Jena D. Hwang, Saya Kanno, Hiromi Wakaki,
Yuki Mitsufuji, and Antoine Bosselut. Comfact: A bench-
mark for linking contextual commonsense knowledge.
In
Yoav Goldberg, Zornitsa Kozareva, and Yue Zhang, editors,
Findings of the Association for Computational Linguistics:
EMNLP 2022, Abu Dhabi, United Arab Emirates, Decem-
ber 7-11, 2022, pages 1656–1675. Association for Compu-
tational Linguistics, 2022. 2, 10

[7] Yash Goyal, Tejas Khot, Douglas Summers-Stay, Dhruv Ba-
tra, and Devi Parikh. Making the v in vqa matter: Elevating
the role of image understanding in visual question answer-
In Proceedings of the IEEE conference on computer
ing.
vision and pattern recognition, pages 6904–6913, 2017. 10
[8] Drew A Hudson and Christopher D Manning. Gqa: A new
dataset for real-world visual reasoning and compositional
question answering. In Proceedings of the IEEE/CVF con-
ference on computer vision and pattern recognition, pages
6700–6709, 2019. 10

[9] Harsh Jhamtani and Taylor Berg-Kirkpatrick. Learning to
describe differences between pairs of similar images.
In
Ellen Riloff, David Chiang, Julia Hockenmaier, and Jun’ichi
Tsujii, editors, Proceedings of the 2018 Conference on Em-
pirical Methods in Natural Language Processing, Brussels,
Belgium, October 31 - November 4, 2018, pages 4024–4034.
Association for Computational Linguistics, 2018. 10
[10] Dongfu Jiang, Xuan He, Huaye Zeng, Cong Wei, Max Ku,
Qian Liu, and Wenhu Chen. Mantis: Interleaved multi-image
instruction tuning. arXiv preprint arXiv:2405.01483, 2024.
10

[11] Liwei Jiang, Antoine Bosselut, Chandra Bhagavatula, and
Yejin Choi. ”i’m not mad”: Commonsense implications of
In Kristina Toutanova, Anna
negation and contradiction.
Rumshisky, Luke Zettlemoyer, Dilek Hakkani-T¨ur, Iz Belt-
agy, Steven Bethard, Ryan Cotterell, Tanmoy Chakraborty,
and Yichao Zhou, editors, Proceedings of the 2021 Confer-
ence of the North American Chapter of the Association for
Computational Linguistics: Human Language Technologies,
NAACL-HLT 2021, Online, June 6-11, 2021, pages 4380–
4397. Association for Computational Linguistics, 2021. 2,
10

[12] Hugo Laurenc¸on, L´eo Tronchon, Matthieu Cord, and Victor
Sanh. What matters when building vision-language models?
arXiv preprint arXiv:2405.02246, 2024. 10

[13] Junnan Li, Dongxu Li, Silvio Savarese, and Steven Hoi.
Blip-2: Bootstrapping language-image pre-training with
In In-
frozen image encoders and large language models.
ternational conference on machine learning, pages 19730–
19742. PMLR, 2023. 1, 9

[14] Chenghua Lin, Dong Liu, Wei Pang, and Zhe Wang. Sher-
lock: A semi-automatic framework for quiz generation using
a hybrid semantic similarity measure. Cognitive computa-
tion, 7:667–679, 2015. 2

[15] Haotian Liu, Chunyuan Li, Yuheng Li, Bo Li, Yuanhan
Zhang, Sheng Shen, and Yong Jae Lee. Llava-next: Im-
proved reasoning, ocr, and world knowledge, January 2024.
1, 10

[16] Haotian Liu, Chunyuan Li, Qingyang Wu, and Yong Jae Lee.
Visual instruction tuning. Advances in neural information
processing systems, 36, 2024. 1, 9

[17] Zhiliang Peng, Wenhui Wang, Li Dong, Yaru Hao, Shaohan
Huang, Shuming Ma, and Furu Wei. Kosmos-2: Ground-
ing multimodal large language models to the world. arXiv
preprint arXiv:2306.14824, 2023. 10

[18] Hanoona Rasheed, Muhammad Maaz, Salman Khan, and Fa-
had S. Khan. Llava++: Extending visual capabilities with
llama-3 and phi-3, 2024. 10

[19] Nils Reimers and Iryna Gurevych. Sentence-bert: Sentence
embeddings using siamese bert-networks. arXiv preprint
arXiv:1908.10084, 2019. 3

[20] Shuhuai Ren, Linli Yao, Shicheng Li, Xu Sun, and Lu
Hou. Timechat: A time-sensitive multimodal large language
model for long video understanding. ArXiv, abs/2312.02051,
2023. 10

[21] Maarten Sap, Ronan Le Bras, Emily Allaway, Chandra
Bhagavatula, Nicholas Lourie, Hannah Rashkin, Brendan
Roof, Noah A. Smith, and Yejin Choi. ATOMIC: an at-
las of machine commonsense for if-then reasoning.
In
The Thirty-Third AAAI Conference on Artificial Intelligence,
AAAI 2019, The Thirty-First Innovative Applications of Arti-
ficial Intelligence Conference, IAAI 2019, The Ninth AAAI
Symposium on Educational Advances in Artificial Intelli-
gence, EAAI 2019, Honolulu, Hawaii, USA, January 27 -
February 1, 2019, pages 3027–3035. AAAI Press, 2019. 10
[22] Xiangqing Shen, Yurun Song, Siwei Wu, and Rui Xia. Vcd:
Knowledge base guided visual commonsense discovery in
images. arXiv preprint arXiv:2402.17213, 2024. 10

[23] Xiangqing Shen, Siwei Wu, and Rui Xia. Dense-atomic:
Towards densely-connected ATOMIC with high knowledge
coverage and massive multi-hop paths. In Anna Rogers, Jor-
dan L. Boyd-Graber, and Naoaki Okazaki, editors, Proceed-
ings of the 61st Annual Meeting of the Association for Com-
putational Linguistics (Volume 1: Long Papers), ACL 2023,
Toronto, Canada, July 9-14, 2023, pages 13292–13305. As-
sociation for Computational Linguistics, 2023. 10

[24] Amanpreet Singh, Vivek Natarjan, Meet Shah, Yu Jiang,
Xinlei Chen, Dhruv Batra, Devi Parikh, and Marcus
Rohrbach. Towards vqa models that can read. In Proceed-
ings of the IEEE Conference on Computer Vision and Pattern
Recognition, pages 8317–8326f, 2019. 2, 10

[25] Robyn Speer, Joshua Chin, and Catherine Havasi. Concept-
net 5.5: An open multilingual graph of general knowledge.
In Proceedings of the AAAI conference on artificial intelli-
gence, volume 31, 2017. 10

[26] Quan Sun, Yufeng Cui, Xiaosong Zhang, Fan Zhang, Qiy-
ing Yu, Zhengxiong Luo, Yueze Wang, Yongming Rao,
Jingjing Liu, Tiejun Huang, and Xinlong Wang. Gener-
ative multimodal models are in-context learners. CoRR,
abs/2312.13286, 2023. 10

[27] Fei Wang, Xingyu Fu, James Y. Huang, Zekun Li, Qin Liu,
Xiaogeng Liu, Mingyu Derek Ma, Nan Xu, Wenxuan Zhou,

Kai Zhang, Tianyi Lorena Yan, Wenjie Jacky Mo, Hsiang-
Hui Liu, Pan Lu, Chunyuan Li, Chaowei Xiao, Kai-Wei
Chang, Dan Roth, Sheng Zhang, Hoifung Poon, and Muhao
Chen. Muirbench: A comprehensive benchmark for robust
multi-image understanding. CoRR, abs/2406.09411, 2024.
2, 10

[28] Weihan Wang, Qingsong Lv, Wenmeng Yu, Wenyi Hong, Ji
Qi, Yan Wang, Junhui Ji, Zhuoyi Yang, Lei Zhao, Xixuan
Song, Jiazheng Xu, Bin Xu, Juanzi Li, Yuxiao Dong, Ming
Ding, and Jie Tang. Cogvlm: Visual expert for pretrained
language models, 2023. 10

[29] Siwei Wu, Yizhi Li, Kang Zhu, Ge Zhang, Yiming Liang,
Kaijing Ma, Chenghao Xiao, Haoran Zhang, Bohao Yang,
Wenhu Chen, Wenhao Huang, Noura Al Moubayed, Jie Fu,
and Chenghua Lin. Scimmir: Benchmarking scientific multi-
modal information retrieval. In Proceedings of the 62nd An-
nual Meeting of the Association for Computational Linguis-
tics (ACL), findings, 2024. 2

[30] Yuanhan Zhang Yuan Liu, Haodong Duan, Bo Li, Yike Yuan
Songyang Zhang, Wangbo Zhao, Jiaqi Wang, Conghui He,
Ziwei Liu, and Dahua Lin Kai Chen. Mmbench: Is your
multi-modal model an all-around player? arXiv:2307.06281,
2023. 2, 10

[31] Xiang Yue, Yuansheng Ni, Kai Zhang, Tianyu Zheng, Ruoqi
Liu, Ge Zhang, Samuel Stevens, Dongfu Jiang, Weiming
Ren, Yuxuan Sun, Cong Wei, Botao Yu, Ruibin Yuan, Ren-
liang Sun, Ming Yin, Boyuan Zheng, Zhenzhu Yang, Yibo
Liu, Wenhao Huang, Huan Sun, Yu Su, and Wenhu Chen.
Mmmu: A massive multi-discipline multimodal understand-
ing and reasoning benchmark for expert agi. In Proceedings
of CVPR, 2024. 2

[32] Hang Zhang, Xin Li, and Lidong Bing. Video-llama: An
instruction-tuned audio-visual language model for video un-
derstanding.
In Yansong Feng and Els Lefever, editors,
Proceedings of the 2023 Conference on Empirical Methods
in Natural Language Processing, EMNLP 2023 - System
Demonstrations, Singapore, December 6-10, 2023, pages
543–553. Association for Computational Linguistics, 2023.
10

[33] Bingchen Zhao, Yongshuo Zong, Letian Zhang, and Tim-
othy Hospedales. Benchmarking multi-image understand-
ing in vision and language models: Perception, knowl-
edge, reasoning, and multi-hop reasoning. arXiv preprint
arXiv:2406.12742, 2024. 2, 10

[34] Wenting Zhao, Justin T. Chiu, Claire Cardie, and Alexan-
der M. Rush. Abductive commonsense reasoning exploit-
ing mutually exclusive explanations. In Anna Rogers, Jor-
dan L. Boyd-Graber, and Naoaki Okazaki, editors, Proceed-
ings of the 61st Annual Meeting of the Association for Com-
putational Linguistics (Volume 1: Long Papers), ACL 2023,
Toronto, Canada, July 9-14, 2023, pages 14883–14896. As-
sociation for Computational Linguistics, 2023. 2, 10

Figure 7. Sampled MMRA examples for each task. The bold and underlined options indicate they are the golden answers.

A. Result Exact Matching Rule

Due to significant differences in the response styles of
various LLMs and chat templates, the content format of
model answers can vary greatly. To gap this discrepancy

and accurately reflect the responses of different models, we
have developed a specialized Exact Matching Rule.

For Multiple-Choice questions: First, we use regular ex-
pressions to attempt to directly extract the matching content

Question:Do both images express similar emotions?Options:Ture/FalseExplanation: The two men in the picture are both laughing, both expressing a happy emotionMentalitySImilarityQuestion Type: Choice QuestionGranularity: EntityQuestion:Which two entities, respectively in Fig1 and Fig2, all near a same entity?Options:A. The toy mouse in Fig1 and the person in Fig2B. The toy mouse in Fig1 and the towel in Fig2C. There are no answer of this questionD. The toy mouse in Fig1 and the toy bear in Fig2Question Type: Choice QuestionGranularity: EntityQuestion:Are there any entities in Fig1 and Fig2 that have the same shape?Options:Ture/FalseExplanation: The traffic signs in both pictures are rectangularQuestion Type: Choice QuestionGranularity: EntityNearSameEntityAppearanceSimilarityQuestion:Based on the Fig1 and Fig2, which entities have the same usage?Options:A. There is no entity have same usageB. Skateboarding and snowboarding bring riders together, fostering a sense of communityC. Skateboarding and snowboarding are both recreational activitiesUsageSimilarityQuestion Type: Choice QuestionGranularity: EntityQuestion:Which two entities in Fig1 and Fig2 are in the same relative position in the images?Options:A. Curtain in Fig1 and towels in Fig2B. Pillow in Fig1 and mirror in Fig2C. Pillow in Fig1 and stairs in Fig2curtain rod in Fig1 and sink in Fig2D. curtain rod in Fig1 and sink in Fig2Question Type: Choice QuestionGranularity: EntityQuestion:Which two entities, respectively in Figure 1 and Figure 2, are made of the same material?Options:A. there are no entities of the same material in figure one and figure twoB. fence in figure 1 and grass in figure 2C. bench in figure 1 and tree in figure 2D. ocean in figure 1 and grass in figure 2Question Type: Choice QuestionGranularity: EntityRelativePosiitionSimilarMaterialEntity LevelQuestion:Are those pictures similar in environment?Options:A. Both pictures depict the environment around a rural railwayB. Both pictures are close-ups of a roomC. Both pictures depict outdoor snow in winterD. Both pictures depict a sunny winter day in a certain European countryEnvironmentQuestion Type: Choice QuestionGranularity: GlobalQuestion:What are the similarities between these two pictures in terms of structure and layout?Options:A. The distribution of entities in the pictures follows a similar pattern or arrangementB. There is no obvious relationship between the two pictures in terms of layoutC. Each picture has a prominent entityQuestion Type: Choice QuestionGranularity: GlobalQuestion:Please judge the spatial relation between Fig1 and Fig2.Options:A. Fig1 is a close-up of the surface of Fig2B. Fig1 is a close-up of the interior of Fig2C. Fig1 and Fig2 are shots of the same object from different parallel perspectivesD. Fig1 and Fig2 have no relation in spatial viewQuestion Type: Choice QuestionGranularity: GlobalLayoutObservationAngleQuestion:In this two pictures depict a similar events Options:A. Airplane taking offB. Train stopC. Climbing mountainD. Riding BikeSimilarEventQuestion Type: Choice QuestionGranularity: GlobalQuestion:Is there a chronological relation between Fig1 and Fig2?Options:Ture/FalseExplanation: These two pictures depict the moments before and after two people fencing in the same sceneQuestion Type: T/F QuestionGranularity: GlobalSubEventGlobal LevelQuestion Type

T/F Question

Choice Question

Prompt Template

You will be giving one question and two
images. Please only answer the question
with Yes or No. Questions: {question}.
Please give me your answer.

You will be giving one question, two im-
ages, and four options, one of them is cor-
rect. Please choose one of the four options.
The question is: {Question}. The options
are: [A: {A}, B: {B}, C: {C}, D: {D}]
Please tell me the answer in the format if
[A], [B], [C] or [D].

Table 5. The designed prompt template for the task in our MMRA
benchmark.

within parentheses, i.e., extracting Answer: “A” from “(A)”.
If this is unsuccessful, we then attempt to match option la-
bels (A-D) from the entire response content and return the
option with the highest match count. If the response does
not contain any option label information, we try to match
the option content directly within the response and return
the corresponding option label.
For True/False questions: We use regular expressions to
match “yes” or “no” within the response content. If there
are multiple matches, we return the result that appears the
most frequently.

B. Designed Template

In this part, we present our designed prompt template for

both Choice Question and T/F Question in the Tab 5

C. Sampled examples from MMRA bench-

mark

In order to comprehensively show our benchmark, we
select a sample for each task and present then in the Tab 7.
We design two kinds of tasks (i.e., Choice Question and
T/F Question). For each example, we show the image pair,
question and options.

