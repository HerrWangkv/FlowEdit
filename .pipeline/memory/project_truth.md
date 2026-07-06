# Project Truth
_最后同步：2026-07-06T16:35:00Z_

## 研究主题
基于 FlowEdit 与 VGGT 几何约束的训练自由多视角一致图像编辑

## 当前阶段
experiment — 总体进度：6/7 tasks.json 任务完成（G2.3 pending）；本轮新增 Survey S2 + 相位/注意力对应诊断（未登记为正式 task）

## 已确认决策
- 2026-07-06 DTCWPT 小波锁相经 J=5 复活并确立为主线 SOTA 正候选：WaveLock J=5，最优区间 c=0.03125~0.04，9/9 狮子逃逸，DINO-Inst=0.9040。小波局部对齐（空间定位+方向选择性）大幅超越全局 FFT。
- 2026-07-06 **[本轮新增] FLUX 自身注意力是"语义对应"而非"几何对应"**——经 RoMa 几何 GT 定量证伪（详见风险项与 `.pipeline/docs/correspondence_results.md`）。这为"grid 给身份一致但不给位姿一致"的核心现象提供了因果解释。
- 2026-07-04 C1 探针批准（bear 政策显式豁免）：ChordEdit 单步 + DINO-到-G1 身份目标。
- 2026-07-04 G3.2 PASS 暂缓（Conductor 目检否决）；G3.3 前景位姿验证；反过拟合政策锁定（bear 场景 ~25 轮累积拟合，新 PASS 不再自动构成方法证据）。
- 2026-07-04 G2（可微端点引导）整线归档：rotation 三轮不动，÷3 奖励代理与最终几何脱耦。

## 阶段进展摘要

### Survey
- **S1（2026-07-03）**：warp-free 多视角编辑文献（ChordEdit 8 篇），gap_matrix v1。
- **S2（2026-07-06，本轮）**：注意力-对应 / 训练自由多视角编辑 / inversion-free flow + 频域分解 三方向。下载 28 篇 PDF + pdfminer OCR，literature_bank 新增 19 篇（总计 27）。产出 gap_matrix v2（`.pipeline/docs/gap_matrix.md`）。
  - **核心 gap 确认开放**：无人用"冻结编辑器自身的注意力"作为免调参、单前向的跨视角对应场来给强语义重塑下的多视角编辑做位姿锁定。
  - 最接近先例 **2511.22228**（Correspondence Guidance）用外部 RoMa + 反传引导 loss + 外观相似假设（禁止跨物种）；**2402.14792**（QNeRF）用自身 query 但需相机位姿 + 逐次 NeRF 优化；**2306.03881**（DIFT）证明冻结特征含对应但从未用于编辑。

### Ideation
- canonical 低频位移 + 每视角高频；两段式（grid 定身份 + native refinement）。
- 频域协同解耦的小波相位锁相（WaveLock/WaveGate J=5）。
- **[本轮] 注意力对应假说**：grid+FLUX 全局注意力已隐含跨视角对应 → 拟读出作位姿锁定场。**该假说已被本轮实验部分证伪**（FLUX 注意力语义≠几何）。

### Experiment
- WaveLock J=5（c=0.03125~0.04）：9/9 狮子，DINO-Inst=0.9040 / FG-Mode=0.9303，牢固 SOTA。
- 独立视角无约束编辑对照：9/9 逃逸但 3D 一致性崩溃（DINO-Inst=0.7513, FG-Mode=0.8197），确证 grid 约束必要性。
- **[本轮] 对应诊断三连（`.pipeline/docs/correspondence_results.md`）**：
  1. **VGGT 显式 warp ≈ RoMa GT**（PCK@.05=1.0，medEE 0.9–2.8%）——非弱环节；"6–10px 不精确"仅 ~1% 归一化。
  2. **VGGT 特征 NN@L23 弱**（PCK@.05≈0.33–0.53），但**VGGT 注意力在中层 global block 13–15 强**（PCK@.05≈0.85，几何对应），末层 block 23 是弥散实例注意力。
  3. **FLUX 自身联合注意力：语义对应**——block 18 视觉上"头→头"命中所有 9 视角，但对 RoMa 几何 GT 仅 PCK@.05≈0.25 且 **44–55% gross（>0.15）误差**，呈双峰（近侧正确 + 对侧 gross）= 左右镜像混叠。

### Publication
暂无论文结构；theory §12 已完成（历史）。

## 当前最佳实验结果
DINO-Inst = 0.9040（Grid_WaveLock J=5 c=0.03125，2026-07-06）；FG-Mode = 0.9303（c=0.04）；Lion = 9/9。

## 方向调整记录
- [~2026-06] 光流+GT geometry → VGGT-only。
- [2026-07-03] 单场 native 双范式穷尽 → 两段式（grid 定身份 + native refinement）。
- [2026-07-04] Stage 2 三路线全负 → bear 线一度终止转论文。
- [2026-07-06] VelHP 重开 bear 线，验证 9/9 连贯狮子。
- [2026-07-06] DTCWPT 小波锁相 J→5 突破低频死锁，斩获 SOTA（9/9, DINO-Inst=0.904）。
- [2026-07-06] 顶会新颖性再审 → Survey S2 + 注意力对应假说。
- [2026-07-06] **注意力对应假说部分证伪**：FLUX 注意力=语义（含左右混叠），不能单独作几何位姿锁；VGGT 显式 warp 才是几何准确源。方向收敛为"语义/几何分离的诊断 + 注入廉价几何对应或结构性相位锁"。

## 风险 / 阻塞项
- **核心学术定位待定（决策点）**：注意力对应的"最优雅版本"（用编辑器自身注意力做位姿锁）已被证伪——FLUX 注意力语义化、镜像混叠，直接用会锁到错误对应甚至诱发 180°/左右翻转。两条自洽路线待选：
  1. **注入廉价几何对应**：VGGT 显式 warp（≈RoMa 精度、免外部 matcher、免反传）消歧 FLUX 语义注意力 → 修位姿同时保 FLUX 身份。
  2. **结构性位姿锁（WaveLock 故事，现已被解释清楚为何必要）**：相位锁免对应地强制每 cell 朝向/位置，绕开混叠；J=5 SOTA 是其有效性证据，本轮诊断补上了"为何需要"的因果链。
- 用户不倾向"两段式像素空间 Composite 后处理"与新增手工超参；要求单前向 ODE 内、Parameter-free 地解耦"语义重塑"与"3D 几何一致性"。
- bear 单场景累积拟合 ~25 轮；任何新方法主张须冻结管线跨 2–3 新场景复现方成立。
