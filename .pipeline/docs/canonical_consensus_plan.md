# Canonical State-Space Consensus — Execution Plan

_创建：2026-07-02。状态：待执行。此文档是自包含任务包，可直接交给一个新的 Opus agent 执行。_

## 0. 背景与动机（为什么放弃 gamma 标定）

`docs/mv_flowedit_theory.md` §10.2 的诊断：源域几何一致性 ≠ 目标域语义一致性。现有全部分支
（symmetric 72-edge WLS、Anchor K/V、causal、semantic gate、self-validate、temporal prototype）
都在软惩罚图加权（gamma/degree/ρ/τ）之上打补丁。本计划做四项结构性重构，
其中 Stage A 使 gamma 参数在结构上不再存在，**原定的 "causal gamma 标定" 任务作废**。

理论依据（theory doc §8.2）：γ→∞ 时 WLS 退化为向 warp-consistent 子空间的投影。
本计划直接参数化该子空间，并把约束对象从逐步瞬时场改为积累状态位移。

统一公式：编辑 = 单一 canonical 低频位移场（跨视角硬一致、跨时间持久）+ 每视角自由高频细节：

```
D_k^(m) = z_k^(m) − z_0^(m)                     # 积累编辑位移（FlowEdit 的 z 是干净 latent）
e*_k    = argmin_e Σ_m ‖S_m^{1/2} (W_{m←canon} e − D_k^(m))‖²   # 单一 canonical 场
D_k^(m) ← D_k^(m) + α_k · LP_r( W_{m←canon} e*_k − D_k^(m) )    # 只修正低频、只按 α 混合
z_k^(m) = z_0^(m) + D_k^(m)
```

关键性质（每条都要有单元测试）：
- α=0 或单视角 → 精确退化为原始 FlowEdit（数值精度内）。
- gamma、degree normalization、causal ρ/τ、root/order 依赖全部消失；剩余旋钮只有 α_k 和 LP 半径 r_k。
- 状态是持久的 → 时间一致性免费；mode hopping 只是被后续步骤修正的扰动。
  temporal prototype / EMA / hysteresis 机制全部不再需要。
- 早期错误可被后续步骤纠正（逐步场投影在 α 退火后无法做到）。
- 法方程 `(Σ_m Wᵀ S_m W) e = Σ_m Wᵀ S_m D^(m)`：9 个 warp 项而非 72 条边，未知量 1 个场而非 M 个。

## 1. 代码现状（必读文件）

- `FlowEdit_utils.py` (574 行)：FlowEdit 主循环，MV 投影的调用点在 active-step 更新处。
- `mvflow/wls.py` (167 行)：`WarpWLSProjector`，含 `_warp`（`grid_sample`）和 `_warp_adjoint`
  （精确 VJP）——canonical solver 直接复用这两个原语。
- `mvflow/geometry.py` (215 行)：`VGGTSceneGeometry._flow_between` 构造任意视角对的
  projective warp + trust map；canonical warp 就是 `_flow_between(m, canon)`。
  `estimate_vggt_geometry` 是 VGGT 推理入口（Stage B 复用）。
- `mvflow/frequency.py`：`lowpass_fft` / `apply_lowfreq_residual`。
- `mvflow/schedules.py`：α/γ 调度；保留 α，γ 路径不删（旧配置仍是消融基线）。
- `tests/test_mvflow.py`：现有 38 项测试必须全部保持通过。
- 输入：`mv_edits_bear.yaml`（9 个 IN2N bear views，target = stone lion）。
- 指标基线（theory doc §10 表）：symmetric（Edit-Ph 0.0861 / FG ModeCons 0.8472 最好），
  causal（Ph 0.1460 / CLIP-Dir 0.0733 最好）。

## 2. Stage A — CanonicalStateProjector（核心，先做）

新文件 `mvflow/canonical.py`：

1. **Canonical 域（第一版从简）**：选覆盖率最高的视角为 canonical grid
   （用 Σ_m S_{canon←m} 的均值选，或配置显式指定；bear 场景中间视角即可）。
   其余视角中 canonical 未覆盖的像素 S=0 → 该处 D 不被修正（自然回退到原 FlowEdit）。
   在 docstring 里注明扩展方向：VGGT 点云域 / 多 chart 并集。
2. **求解器**：matrix-free PCG 解 `(εI + Σ_m Wᵀ S_m W) e = Σ_m Wᵀ S_m D^(m)`，
   ε≈1e-4 保证 SPD（未覆盖 canonical 像素处 Σ WᵀSW 可能为 0）。
   复用 `wls.py` 的 `_warp`/`_warp_adjoint`；Jacobi 预条件用 diag ≈ ε + Σ_m warp(S_m)。
3. **注入点**：`FlowEdit_utils.py` 中每个 active step 的 Euler 更新**之后**，
   对 D 做上述修正。原逐步场投影路径保留为配置分支，不删除。
4. **调度**：复用现有 α_k 与 LP 半径调度语义。注意 α 现在作用于状态残差而非场残差，
   语义略变（每步都在纠正积累误差），初始建议 α 常数 0.3–0.5 + 现有 `n_max` 窗口，
   末段 α→0 与现有 annealing 哲学一致。
5. **测试（追加到 `tests/test_mvflow.py`）**：
   - α=0 → 与原 FlowEdit 轨迹逐位一致；
   - 单视角 / 无覆盖 → no-op；
   - D 已 warp-consistent（构造 D^(m)=W_{m←c} e_true）→ 修正 ≈ 0，且 e* 恢复 e_true（覆盖区内）；
   - 高频保护：修正后 HP(D) 与修正前 HP(D) 一致（LP/HP 互补性，同 §7.1 论证）；
   - PCG 收敛：残差下降到 tol。
6. **配置**：新增 `MV_FLUX_canonical_exp.yaml`（在 `MV_FLUX_exp.yaml` 基础上改），
   开关命名建议 `--mv-canonical-state`、`--mv-canonical-view`、`--mv-canonical-alpha-schedule`。
7. **运行与评估**：GPU 空闲卡跑 bear→stone-lion 全量；报告四指标
   （Ph、Edit-Ph、CLIP-Dir、FG ModeCons，`mvflow/evaluation.py`），
   连同 grid 图存入 `outputs/`，结果追加到 `.pipeline/memory/experiment_ledger.md`。

**Stage A 成功判据**（Pareto 支配目标，不要求全部最优）：
CLIP-Dir ≥ 0.05 且 FG ModeCons ≥ 0.83 且 Edit-Ph ≤ 0.095。
若不达标也要完整记录 ledger + 每步诊断（PCG iters、覆盖率、修正幅度 ‖ΔD‖/‖D‖）再停下分析。

## 2b. Stage A′ — 多 chart canonical（Stage A 复盘后新增，当前优先）

### 背景：Stage A 结果与诊断结论（2026-07-02，详见 ledger）

Stage A 机制验证全部通过，但 FG-Mode 0.815 < 0.83 未达标。`diagnose_coverage.py`
的 coverage-split 诊断给出精确病因：

- canon_view=2 的逐视角覆盖率是**双峰**的：`0.55 0.60 1.00 0.48 0.12 0.05 0.05 0.01 0.00`。
  视角 4–8 几乎或完全无约束（VGGT 可见性超过 ±2 视角即衰减到零）。
- **FG-cov 四变体统计上相同（0.744–0.757）**：canonical 在能作用的区域已追平 72 边
  symmetric——机制不弱，竞争假设（低频位移共识带不动 mode identity）被排除。
- FG-all 差距（−0.046）大于任一列内差距 → 损失大头在 **cov×unc 交叉对**：约束图断裂为
  {0..3} 与 {4..8} 两个各自连贯的块，模式断层沿覆盖率边界走（grid 顶排熊/底排狮）。

**结论：病因是图连通性，不是覆盖率数字本身。** naive 多 chart（只追覆盖率）会以
"N 个连贯块"的形式复发同一失败。以下规格包含连通性要求。

### 公式

chart 集 $\mathcal{C}=\{c_1..c_K\}$（K≤4），每个 chart 带一个场 $e_c$（该视角 grid 上）。

```
β_c^(m)(x) = S_{m←c}(x) / (Σ_{c'} S_{m←c'}(x) + ε)          # partition of unity
P^(m)      = Σ_c β_c^(m) · W_{m←c} e_c                        # blended 预测
{e_c*}     = argmin Σ_m ‖S_m^{1/2} (P^(m) − D^(m))‖² + ε Σ_c ‖e_c‖²
             其中 S_m = clamp(Σ_c S_{m←c}, max=1)             # 总 trust
D^(m)     ← D^(m) + α_k · LP_r( gate_m · (P^(m) − D^(m)) )    # gate_m = (Σ_c S_{m←c} > 0)
```

要点：
- **联合求解**（不是 K 个独立星形问题）：法方程含交叉项 $W_c^\top β_c S β_{c'} W_{c'}$，
  chart 间通过共享观测真正耦合——这正是诊断要求的连通性来源。仍 SPD（εI 正则掉
  重叠区的 β 加权零方向），一次 PCG 解 stacked (K,C,H,W)。
- 每个 chart 对自己的视角是 identity warp、full trust（锚定，同 Stage A）。
- K=1 时必须精确退化为现有 `CanonicalStateProjector`（单元测试）。

### Chart 选择（贪心 + 连通性约束）

1. 第一个 chart：现有 `_auto_canon_view`（最大 incoming trust mass）。
2. 迭代加入使并集覆盖率 `mean_m mean_x min(1, Σ_c S_{m←c})` 边际增益最大的视角，
   **但要求**新 chart 与至少一个已选 chart 的重叠质量
   `overlap(c,c') = Σ_m mean_x(S_{m←c}·S_{m←c'})` ≥ `min_link` 阈值。
3. 停止条件：覆盖率 ≥ 0.85 或 K=4。本场景可见性 ±2 视角 → 预期选出 3–4 个
   间隔 ≤2–3 的 chart，而非 2 个。

### 逐步诊断（必须输出，块断裂要在数字上可见）

- 并集 coverage（gate 均值）与 Stage A 的 0.359 对比；
- **每对相邻 chart 的有效耦合** `Σ_m mean(β_c β_{c'} S_m)`，低于阈值时打 warning；
- pcg_iters / residual / ‖ΔD‖/‖D‖（同 Stage A）。

### 测试（追加）

- K=1 与 `CanonicalStateProjector` 输出逐位一致；
- covered 像素上 Σβ_c = 1（partition of unity）；
- 多 chart warp-consistent 恢复：构造 D = blended 已知 {e_c}，覆盖区内恢复；
- α=0 精确 no-op；
- 贪心选择器在 bear 几何上产出 ≥3 chart 且覆盖率 ≥0.85、任意 chart 连通。

### 配置与运行

- `MV_FLUX_canonical_multi_exp.yaml`：基于 strong（α 0.8→0，Edit-Ph 已过线）；
  新开关 `--mv-canonical-charts auto|<list>`、`--mv-canonical-max-charts 4`、
  `--mv-canonical-min-coverage 0.85`、`--mv-canonical-min-link`。
- 评估：`evaluate_edits.py` 四指标 + **`diagnose_coverage.py` 用并集 gate 重跑拆分**
  （要求 cov×unc 断层消失）。
- 成功判据（自建 evaluator 尺度，以基线重测值为参照）：FG-Mode ≥ 0.83、
  Edit-Ph ≤ 0.095、CLIP-Dir ≥ causal 基线 0.2025。预期副作用：覆盖率上升会压
  CLIP-Dir（约束变多）——看 Pareto，若 CLIP-Dir 仍 > symmetric 基线 0.1701 且
  FG-Mode 达标即算成功。

## 3. Stage B — 目标域几何刷新（Stage A′ 成功后更新，2026-07-02 晚）

### 动机（由 A′ 结果定量确认）

A′ 修复图断裂后指标移动精确符合"源域几何权衡"预测：覆盖率↑ → FG-Mode +0.028、
CLIP-Dir −0.078。在源域几何框架内继续调 chart/覆盖率只会沿同一 Pareto 前沿滑动。
剩余缺口（CLIP-Dir 0.1861 → 主判据 0.2025+）性质上是**源几何 vs 目标几何的域差**
（§10.2）：用熊的 warp 做共识，共识越强越像熊。Stage B 换掉约束本身。

### B0（必做前置）：PCG 收敛验证

A′ 的全部指标测自**未收敛**的共识解（K=4 联合系统 40 iter 打满、相对残差 3–6e-3，
而 K=1 是 10 iter 到 1e-5）。在 B 开工前：

1. `max_iters` 提到 100（如仍打满，改进预条件：当前 Jacobi 对角是
   `ε + Σ_c warp_adjoint(β_c² S_m)` 的近似，检查交叉项是否该进对角）重跑
   `MV_FLUX_canonical_multi_exp.yaml`（~6 分钟）。
2. 两种结局都记 ledger：指标不动 → A′ 数字固化，B 的对比基线用它；指标动了 →
   以收敛版为准重报 A′ 行，**B 的所有对比必须以收敛版为基线**，否则改进归因被
   solver 噪声污染。

### B1：几何刷新机制

1. FlowEdit 的 z_k 本身就是干净 latent：在 progress ∈ {0.35, 0.6} 两个 checkpoint
   用 VAE 解码 9 视角当前 z_k（注意显存：解码可逐视角）。
2. 对解码图重跑 `estimate_vggt_geometry`，**并重跑 `select_charts`**——目标形态
   改变可见性/confidence 分布，chart 集不应沿用源域的 [2,7,5,1]；记录新旧 chart
   集与逐视角覆盖率对比。
3. 用新几何重建 `MultiChartCanonicalProjector`（flows、trust、β 全部刷新），替换
   后续步骤所用投影器。
4. 诊断：刷新前后 VGGT confidence 统计、warp 位移变化量、逐视角覆盖率、chart 对
   耦合强度（复用 A′ 的逐步诊断），量化目标形态漂移程度。
5. 防御：刷新后平均 confidence 或覆盖率大幅下降（中间态图像可能模糊/混合形态）
   → 回退上一份几何并记日志；阈值配置化（建议 confidence 均值跌幅 >30% 或
   覆盖率 < A′ 源域值的 0.8 倍即回退）。

### 配置与评估

- `MV_FLUX_canonical_refresh_exp.yaml`：基于 multi（K≤4、α 0.8→0、B0 收敛的
  solver 设置）；新开关 `--mv-geometry-refresh-at 0.35,0.6`、回退阈值开关。
- 评估：`evaluate_edits.py` 四指标，与 B0 收敛版 A′ 及 symmetric/causal 同表；
  `diagnose_coverage.py` 分别用源域 chart 集与刷新后 chart 集跑拆分。
- 消融最小集：refresh at {0.35} vs {0.35,0.6} vs 无（=A′ 基线）。
- 成功判据（自建 evaluator 尺度）：**CLIP-Dir ≥ 0.2025（主判据）**且
  FG-Mode ≥ 0.83 且 Edit-Ph ≤ 0.095。若 CLIP-Dir 提升但 FG-Mode 回落，报告
  Pareto 全景后停下分析，不自动进入调参循环。

## 3b. B2 — 时序反转：先逃逸后共识（B1 复盘后新增，2026-07-02 深夜）

### 动机（B1 的因果链指向共识时机，不是刷新机制）

B1 失败链：早期强共识钉死源盆地 → 中间态解码仍是熊 → VGGT 返回熊几何 →
刷新徒劳。链条里被证伪的是"早共识"，刷新机制本身工作正常（chart 重选、
solver 收敛、防御生效）。实验矩阵缺"**先逃逸后共识 × 刷新几何**"一格。
正面证据：{0.35} grid 中少数视角在 α 退火变弱后逃逸成鬃毛狮——prompt 逃逸
压力一直在，缺的是逃逸**之后**还在场的共识。

### 设计

1. **逃逸窗**：α=0 直到 progress = `t_escape`（默认 0.2），各视角自由进入目标盆地
   （此时 morphology 仍可塑，§3.3）。
2. **刷新点 = t_escape**：解码 z_k（此时应为狮子样中间态）→ `estimate_vggt_geometry`
   + `select_charts` → 重建投影器（复用 B1 全部机制与 ε=1e-2 设置）。
3. **共识窗**：[t_escape, 0.6] 强共识（α 峰值 0.8）合并各视角不相容的目标模式，
   之后照常退火到 0。α schedule 用 manual 模式，如 `[0, 0, 0.8, 0.6, 0.2, 0]`
   （与 t_escape 对齐的 6 knots）。
4. 纯配置/调度级改动：不新增机制代码，只需 schedule + refresh-at 组合成新 yaml
   `MV_FLUX_canonical_b2_exp.yaml`。

### 必出诊断（其中两条是可证伪判据）

- **逃逸确认**：t_escape 处逐视角解码图的 per-view CLIP-Dir（此数据同时喂
  Stage C 的 commitment point 选择）。若逃逸未发生（CLIP-Dir 仍低），t_escape
  太早，试 0.25/0.3 后再判。
- **几何域判据（核心证伪点）**：刷新前后 mean warp 位移与 confidence。B1 中
  变化 <1.5% = 拿到的还是熊几何；B2 若解码已是狮而 warp 仍 ≈ 源（<5% 变化），
  或 confidence 崩塌导致回退源几何，则"刷新拿目标几何"这条路正式证伪，记录后停。
- 常规：chart 集变化、覆盖率、solver 每步收敛、回退决策。

### 评估与判据

- 消融最小集：B2（t_escape=0.2）vs WP 基线 vs B1 {0.35}；t_escape 敏感度仅在
  逃逸确认失败时补 {0.25, 0.3}。
- 成功判据不变（前沿逃逸证书）：CLIP-Dir ≥ 0.2025 ∧ FG-Mode ≥ 0.83 ∧ Edit-Ph ≤ 0.095。
- 次级判读（不达标时）：目标几何是否真拿到（warp 变化量）、共识是否合并了模式
  （FG-Mode 相对逃逸后无共识的走向）。两问答案决定 Stage C 的基座调度。

## 3c. B2.1 — 收口验证 + B3 — 逃逸后 Anchor K/V（B2/C 复盘后新增，2026-07-03）

### 背景

B2 t=0.2 已**严格 Pareto 支配 causal**（0.268/0.841/0.0958 vs 0.2027/0.8403/0.0985）——
离开前沿的构造性证据；证书仅差 Edit-Ph 0.0008。但全部结论建在 seed 10 单 seed 上，
且 Stage C 已显示轨迹级方差存在。Stage C 同时定位了残余瓶颈：模式分裂在**视角粒度**，
现有机制（噪声耦合/平均式共识/时机）都不在该粒度。

### B2.1 第一部分：seed 稳健性（优先，先跑）

- B2 t=0.2 原配置（`MV_FLUX_canonical_b2_exp.yaml`）不动，seeds {20, 30, 40}
  （连同已有 seed 10 共 4 个）。
- 报告四指标 mean±std 与逐 seed 证书通过情况。回答一个问题：Edit-Ph 0.0958 vs
  门槛 0.095 的差距是否在 seed 噪声带内。

### B2.1 第二部分：机制驱动的有界修正（3 个变体，seed 10，各改一处）

逃逸窗残余发散是 Edit-Ph 超线的机理假设，三个变体各测一个来源：

| 变体 | 改动 | 假设 |
|---|---|---|
| soft-escape | 逃逸窗 α=0.1（非 0） | 微弱约束抑制发散但不锁盆地 |
| long-consensus | 共识窗延长到 0.7 | 更多合并时间收敛残余分歧 |
| early-consensus | t_escape=0.15 | 更短逃逸窗积累更少发散 |

**预注册判据，无二轮**：任一变体三条证书全过即胜出；多个过线取 CLIP-Dir 最高；
全不过则以 seed 稳健性结论定夺（若 0.095 在噪声带内，B2 t=0.2 原配置即定型方法）。

### B3 — 逃逸后 Anchor K/V（条件执行：仅当 B2.1 确认稳健或有变体过线）

动机：Anchor K/V 当年被否决是在**早共识体制**下——它广播了源盆地的熊模式。
时序反转后重测：**逃逸后**再开 Anchor K/V，广播的是选定视角的目标（狮子）身份，
恰好作用在 Stage C 证明缺失的**视角粒度**模式协调上。机制现成（`mvflow/semantic.py`）。

1. 激活窗口：仅 progress > t_escape 时启用，β 从 t_escape 起升到峰值 0.3–0.5，
   0.8 前退火到 0（沿用既有 β 调度机制）。
2. anchor 选择：不用旧 auto 规则，改用逃逸诊断数据——t_escape 处解码图
   per-view CLIP-Dir 最高的视角（`diagnose_escape.py` 已产出该数据）。
3. 叠在 B2.1 胜出配置上，一次运行 + 四指标 + grid；重点看 FG-Mode 与 grid 里
   残存熊视角是否消失（这是 B3 的靶子）。
4. 证书同三条；成败都写 ledger 后停，不调 β/anchor 循环。

## 3d. B4 — 逃逸移植 + 实例级指标（2026-07-03，Conductor 定向）

### 背景：证书在实例级一致性上失效

seed 10 的 early-consensus grid 肉眼可见**不是一头狮子**（残存熊视角 + 狮子间
有鬃/无鬃不一）。FG-Mode（掩膜前景 CLIP 余弦）在"大型猫科石雕"层级饱和：
不同实例的狮子两两也能到 0.84。证书三条没有一条度量实例同一性。同时
视角粒度盆地承诺已被三种机制证伪（Stage C 选择=粒度错配；B3 K/V=压不过
自身速度场；共识合并=只合并已逃逸的）。B4 是最后一张粒度正确的机制牌。

### 第一部分（先做）：实例级指标，堵证书盲区

在 `evaluate_edits.py` 增加两个指标（不改动原四指标）：

1. **DINO-Inst**：掩膜前景的 DINOv2（`facebook/dinov2-base`）patch-token 在
   FG mask 内取均值后两两余弦（协议同 FG-Mode，backbone 换 DINOv2、用
   patch 均值不用 CLS）。DINO 对实例细节远比 CLIP 敏感。
2. **Lion-count**：逐视角 CLIP 零样本二分类（"a photo of a lion statue" vs
   "a photo of a bear statue"），报告狮子视角数 /9。

用新指标**重评**：source（sanity：应 9/9 熊）、symmetric、WP、B2 t=0.2、
early-consensus、B3。这张表同时回答"实例一致性的真实地貌"。

### 第二部分：逃逸移植机制

在 t_escape 处（逃逸诊断之后、共识窗开始之前）做**一次性**状态移植：

1. **顽固视角识别**（预注册阈值）：逃逸 per-view CLIP-Dir < 0.02 的视角
   （seed 10 上即 view 0 = 0.009 与 view 7 = −0.027）。
2. **移植操作**：复用现有 canonical 求解器做一次特殊投影——
   - 求解 e 时数据项权重乘以各视角逃逸得分（归一化，clamp≥0）：
     **只有已逃逸视角贡献 canonical 场**；
   - 修正只施加到顽固视角，α=1、LP 照常：
     `D^(m) ← D^(m) + gate_m·LP_r(P^(m) − D^(m))`，m ∈ 顽固集；
   - 其余视角该步不动，之后全体按 early-consensus 调度继续。
   多 chart 并集覆盖（0.93+）解决了单 anchor 对远视角覆盖不足的问题；
   顽固视角保留自己的高频与未覆盖区，后续 ~85% 轨迹足够精修。
3. 与已证伪机制的区分（ledger 里写明）：这不是逐步平均、不是注意力广播、
   不是轨迹选择——是**盆地初始化**：在承诺时刻之前，用已逃逸共识覆写
   顽固视角的低频状态一次。

### 判据（预注册，无调参轮）

- **主判据**：Lion-count ≥ 8/9（early-consensus 当前基准由第一部分测出）
  **且**原三条证书维持通过。
- **辅助**：DINO-Inst 相对 early-consensus 上升；grid 目检残存熊消失。
- 失败也定案：补上第四块证伪（"warp 传输的盆地初始化也救不了"），
  路线一（收缩战场到保形/外观编辑）的 limitation 论证成为铁案。
- 配置 `MV_FLUX_canonical_b4_exp.yaml`（early-consensus + `--mv-escape-transplant`
  + 阈值开关），seed 10 先行；若过主判据再跑 {20,30,40} 稳健性。

## 3e. A0 — 视角感知 prompt 探针 + B5 — 顺序条件补全（2026-07-03，Conductor 定向）

### 背景：四重证伪的边界与两类未试杠杆

四个已证伪机制（平均共识 / K-V 广播 / 轨迹选择 / 状态移植）共享前提：九视角
联合演化，机制只交换信息——全部败于顽固视角自身 denoiser 速度场指向熊。
逃逸诊断显示顽固视角 {0,3,6,8} 是极端侧后视角，狮/熊差异在该角度**局部欠定**
（逃逸 CLIP-Dir ≈ 0.01）。未试杠杆：(1) conditioning（四机制全没动过 prompt）；
(2) 范式切换——顺序条件补全（把顽固视角的问题从"编辑"重定义为"补全"）。

### A0：视角感知 prompt 探针（先做，一次运行）

1. 代码：支持 per-view target prompt（当前 target prompt 全视角共享）。
2. 顽固视角 {0,3,6,8} 换视角限定 prompt（如 "a stone lion statue seen from
   behind, mane visible from the back"，按各视角实际朝向写，读源图确认朝向）；
   其余视角 prompt 不变。叠在 early-consensus 配置上，其余零改动。
3. **评估 prompt 不变**（CLIP-Dir 文本方向仍用原全局 src/tar prompt，保证与
   历史可比；只有生成侧 prompt 改变）。
4. 判读（预注册）：
   - Lion-count ≥ 8/9 → 问题解决，B5 不做；
   - 顽固视角逃逸 CLIP-Dir 显著抬升但最终 < 8/9 → 欠定部分源于 conditioning，
     B5 上（带上有效的 per-view prompt）；
   - 逃逸 CLIP-Dir 不动 → 欠定不在 conditioning，B5 上。

### B5：顺序 warp 条件补全（A0 未达 8/9 时执行）

范式切换：放弃"顽固视角也走联合 FlowEdit"，改为 IN2N 式传播的 training-free 类比。

1. **第一段**：early-consensus 原样跑完，用 Lion-count 分类器 + DINO 聚类
   选出"已完成狮子集"（预期 {1,2,4,5,7} 中的最大一致子集）。
2. **第二段**：顽固视角按覆盖增益排序逐个处理：
   - 条件图 = 已完成视角编辑成品经源几何 warp 到该视角（多源按 trust 混合）；
     覆盖掩膜 M = 并集 trust > 阈值。**注**：B2 已证明该类编辑下 VGGT 几何
     编辑不变（warp 位移 ~1%），所以源几何 warp 编辑后的狮子图仍然有效——
     这是 B2 证伪结果的正面复用。
   - RePaint 式掩膜再生成：该视角单独走 target-conditioned 轨迹，每步覆盖区
     用条件图的 flow-matching 插值态替换、非覆盖区自由演化（prompt 用 A0
     中有效的视角限定版）。接缝用膨胀软掩膜 + 低频混合。
   - 完成后加入已完成集，更新后续视角的条件覆盖。
3. 判据（预注册，无调参轮）：**Lion-count ≥ 8/9 且 DINO-Inst ≥ early-consensus**；
   六指标全报（Edit-Ph/Ph 如实报告，两段式方法可能改变其含义，注明）；
   grid 目检接缝与实例一致性。
4. 失败也定案：conditioning 与补全范式双双证伪后，"实例级 bear→lion 在
   training-free FLUX 上不可达"升级为覆盖两个范式的结论。
5. 风险登记：接缝伪影、全视角均无覆盖的区域（如背面顶部）仍欠定、
   顺序依赖引入的误差级联（与 §7.3 causal 的区别：硬像素条件 vs 软场平均）。

## 3f. W0 — VGGT warp 精度审计（2026-07-03，用户质疑触发；纯诊断，不改方法）

### 动机

B4 Part 1 的 SOURCE 行显示：源图对源图经 warp 的 Ph = **0.0842**，而全部编辑
配置的 Ph 在 0.088–0.099——**方法间差异骑在 warp 噪声地板上**（信号 ~0.004–0.015
vs 地板 0.084）。若 warp 系统性不准：(a) Ph/Edit-Ph 的方法排序可能是噪声；
(b) 共识把不对齐的内容平均，Edit-Ph 与 FG 结论被污染；(c) 六重证伪里依赖
warp 传输的（B4/B5）失败可能部分归因于 warp 而非机理。审计不改任何方法代码。

### 审计项（全部只读诊断，新脚本 `diagnose_warp.py`）

1. **光度地板分解**：逐边（72 条）报告 trusted 区域内 warp(source_n)→source_m
   的 L1 / PSNR，按视角距离 |m−n| 分桶。地板 0.084 的构成：是均匀的还是
   集中在远视角对/特定区域？同时报告 trust 掩膜内外对比（掩膜是否已把
   坏区滤掉、坏的是掩膜内的部分）。
2. **Cycle 误差分布**：forward-backward 投影误差的中位数/P90（px，eval res），
   逐边；当前 gate 阈值 2.0px 只做二值判断，分布形状从没看过。
3. **对照参考匹配器**：用 RoMa（`/storage_local/kwang/repos/RoMaV2` 本地可用，
   装不上则降级 LoFTR/SIFT+RANSAC）在 3 对代表性视角（近/中/远）上产生
   稠密对应作为伪真值，报告 VGGT 投影 warp 与之的逐像素偏差（px，
   中位数/P90，限制在双方高置信区）。
4. **分辨率链条**：VGGT 518×518 → latent res（共识用）与 eval res（指标用）
   的插值误差各自多大；latent 像素尺寸下 warp 误差的相对占比。
5. **可视化**：近/中/远各一对边的 checkerboard 叠加 + 残差热图存盘。

### 判读（决定后续动作）

- **warp 误差小（中位数 ≲1–2px eval res、地板主要来自视角相关光照/非朗伯）**
  → 结论"地板是物理的不是几何的"，Ph 类指标降权、以语义指标为主，泛化战役照旧。
- **warp 误差大且结构性**（远视角对 P90 ≫ 阈值、RoMa 偏差大、trust 掩膜没滤掉）
  → (a) 重新校准 trust gate（cycle 阈值/深度容差）；(b) 评估 RoMa 对应替换或
  精化 VGGT warp（方法仍 training-free）；(c) 受污染的历史结论列表与重评计划。
  此分支回到 Conductor 定夺，不自动改方法。

替代全部逐步候选选择机制，提供 §10.3 要求的 target-aware acceptance。
与 B2 的合成关系：**选择决定进哪个目标盆地，共识负责盆地内的一致性**——
B2 成功则 C 叠在 B2 调度上（commitment point = t_escape，选完轨迹再刷新+共识）；
B2 失败则 C 叠在 WP 基线调度上作独立对照。

1. K=4 条轨迹跑到 commitment point（默认 0.3；若 B2 给出更好的逃逸点则用它）。
   每条内部 shared noise 跨视角，条间 seed 独立。顺序执行 + checkpoint
   （保存 z、D、RNG state，确定性恢复），避免 4× 显存。
2. 每条解码 9 视角，打分 `score = mean per-view CLIP-Dir + λ · FG-Mode`（λ=1，
   复用 evaluate_edits.py 的部件）。
3. 选 argmax 继续跑完；其余丢弃。**必出诊断**：K 条的分数分布与逐条模式分裂
   情况——若 K 条全都视角内分裂且分数接近，"选择也救不了"要在数字上可见。
4. 配置 `--mv-bestofk K`、`--mv-bestofk-commit <progress>`、`--mv-bestofk-lambda`；
   与 canonical/refresh 开关正交可叠加。yaml：`MV_FLUX_canonical_c_exp.yaml`
   （基座按 B2 结果定）。
5. 成功判据同三条门槛。达标与否都写 ledger 后停，不进入 K/λ 调参循环。

## 3g. W1 — RoMa 稠密对照 + 精确 warp 重测 B5（2026-07-03，Conductor 定向）

### 背景

W0 的 verdict 经目检修正（见 ledger 批注）：物体区存在 ~7px（局部 ≥10px）系统性
错位 + 深度边缘拖影。分层影响下唯一被污染的是 **B5**（像素级 warp 硬条件对
精度最敏感，观测到的嫁接/接缝伪影与 warp 缺陷特征吻合）。W1 用精确 warp
重测 B5：通过 → 实例级 bear→lion 复活（病因是 warp 不是范式）；失败 →
范式证伪恢复且更硬（排除了 warp 混杂）。

### 步骤

1. **W1.0 trust 掩膜叠加 checkerboard**（快）：near/far 两对，checkerboard 只显示
   trust>0 区域——回答"可见错位有多少落在共识实际消费的区域内"。
2. **W1.1 装 RoMa**：优先 pip `romatch`（或 clone 官方 repo）。**timebox 半小时**，
   装不通降级 MASt3R / DKM，再不通报告回来（不要烧几小时在环境上）。
3. **W1.2 稠密对照审计**：所有 8 对相邻视角 + 代表性中/远对，物体区（trust>0
   ∩ RoMa certainty 高）内 VGGT vs RoMa 逐像素偏差：中位/P90（px）+ 空间
   误差热图存 `.pipeline/warp_audit/`。这把 W0 的 21 个 SIFT 点升级为稠密真值，
   顺带回答 trust gate 将来是否需要重校。
4. **W1.3 B5 重测**：B5 协议完全不变（同 Stage 1 已完成集、同顺序、同软掩膜、
   同 per-view prompt、同预注册双门槛 Lion ≥ 8/9 ∧ DINO-Inst ≥ 0.8346），
   **唯一改动**：条件图构造所用 warp 换成 RoMa 对应（RoMa certainty 作混合
   权重，低置信区回退 VGGT 或置零）。方法主体（early-consensus）零改动，
   RoMa 只进 B5 条件路径与审计。
5. 预注册判读：
   - 双门槛过 → 实例级 bear→lion 达成，limitation 叙事改写（W0/W1 成为
     "warp 精度是像素级传播的瓶颈"一节）；
   - 仍嫁接/仍不过 → B5 范式证伪**恢复并硬化**（精确 warp 下仍失败），
     ledger 写明后六重证伪表述恢复（B5 行注明"已排除 warp 混杂"）。

## 3h. W2 — RoMa 共识边探针（2026-07-03，Conductor 定向；一次运行）

### 动机

W1.2 证明共识实际消费的相邻对 warp 在 trust 区内带 6–10px 结构性误差。
低通相位论证（~12% 相位误差 → 稳健）是论证不是测量。W2 用一次运行实测：
提升 → 方法升级；不动 → "对 6–10px warp 误差稳健"成为实测结论，
VGGT-only 简洁性得到辩护。两种结果都进论文。

### 设计（单变量隔离：只换对应，不换权重）

1. 为全部 (m, c) chart 对（c ∈ 已选 chart 集，m ≠ c，共 ~32 对）生成 RoMa
   稠密 flow + certainty（复用 W1 的隔离匹配进程 + cache 管线）。
2. 构建共识投影器时：**flow 换 RoMa（certainty > 0.5 处），其余保留 VGGT
   flow；trust 权重完全不变**（仍是 VGGT trust）——保证唯一变量是对应精度。
3. early-consensus 配置其余零改动，seed 10 一次运行 + 六指标。
4. 预注册判读：
   - DINO-Inst 或 FG-Mode 提升 ≥ 0.01，或 CLIP-Dir 提升 ≥ 0.01 且其余不降
     → 候选升级，追加 seeds {20,30} 确认后决定最终方法用哪个几何源；
   - 否则 → VGGT-only 稳健性实测确认，方法冻结，RoMa 不进方法栈。
5. 之后无论结果，进入泛化战役（配置用本步胜者）。

## 3i. N0 — 几何一致 warped noise（2026-07-03，Conductor 定向；新研究弧线开篇）

### 战略背景

泛化战役推迟（Conductor 决策：没有视觉成功的方法不值得泛化）。N0 是成功概率
最高的未试机制：作用在盆地形成**之前**的随机输入上——六重证伪全部作用在
轨迹形成**之后**的信息交换上，不覆盖它。若显效，论文自动成形：warped noise +
时序反转为方法，证伪链降为动机章节，bear→lion 成为主图。

### 第一部分（先做）：新理论文档 `docs/warped_noise_theory.md`

独立新文件（不并入 mv_flowedit_theory.md），必须包含：

1. **问题设定**：当前 CRN 共享噪声（九视角同一张 ε 张量）在几何上不一致——
   同一 3D 表面点在不同视角投影到不同像素，收到的是无关噪声。推导：为什么
   这等价于"表面点级独立采样"，以及它如何允许各视角独立选择语义盆地
   （连接 §3.3 coarse-to-fine：盆地由早期步骤的噪声结构主导）。
2. **分布要求与构造**：warped noise 必须保持每视角边缘分布 N(0,I)。
   naive bilinear warp 白噪声会引入相关性/方差损失——推导为什么，然后给出
   保测度构造（HIWYN/integral noise warping 风格的面积积分重采样，引用
   Chang et al. ICLR 2024 与 Go-with-the-Flow 一类工作）。
3. **canonical 噪声域**：噪声定义在 canonical 域（参考视角或 VGGT 点云），
   经 RoMa-gated warp（W3 已验证）warp 到各视角；未覆盖/去遮挡区域用
   新独立噪声（并论证这不破坏边缘分布）。
4. **latent 分辨率问题**：FLUX 噪声在 latent res（≈92×124，16ch）注入；
   eval-res 像素 warp 如何正确下采样到 latent res（flow 缩放 + 面积聚合），
   误差预算引用 W1 的 6–10px（≈0.6–0.9 latent px）分析。
5. **与 FlowEdit 的结合**：每 active step、每 MC 样本 j：在 canonical 域抽
   ε_canon，warp 到各视角替代当前共享 ε。与 early-consensus 正交叠加。
6. **假设与可证伪预测**：若盆地承诺由早期噪声结构主导，预测顽固视角的
   盆地选择与正面视角相关化 → Lion-count ↑、DINO-Inst ↑；若不动，
   证明盆地由确定性条件分量主导（第七块证伪，同样有价值）。

### 第二部分：实现与探针运行

1. 新 `mvflow/noise.py`：canonical 噪声域 + 保高斯 warp。单测：
   (a) warped noise 每视角边缘统计 ≈ N(0,1)（均值/方差/正态性检验）；
   (b) 覆盖区对应像素噪声相关性高、非覆盖区独立；
   (c) 开关关闭时与现有共享噪声路径逐位一致。
2. 配置 `MV_FLUX_canonical_n0_exp.yaml` = early-consensus + `--mv-warped-noise`，
   其余零改动，seed 10，bear→lion 一次运行。
3. 预注册判读（无调参轮）：
   - Lion-count ≥ 7/9 或 DINO-Inst ≥ 0.845（+0.01）→ 显效，追加 seeds {20,30}
     与一个有界变体（canonical 域：参考视角 vs 点云）确认后回 Conductor；
   - 否则 → 第七块证伪：盆地承诺由确定性条件分量主导，噪声结构不是杠杆；
     写 ledger 后停，回 Conductor 定夺（Video-DiT 先验 / analysis 文章 / 归档）。

## 3j. G0 — Grid 联合漂移探针（2026-07-03，Conductor 定向；证伪格的第八个格子）

### 动机

N0 后机制定位：盆地承诺由**逐视角独立评估的 FLUX 漂移**主导；处方 = 联合漂移。
七次证伪全部保持"漂移逐视角独立 + 外部交换"结构，从未改变漂移的评估域。
FLUX 自身可提供联合漂移：**9 视角拼一张 3×3 grid，当单张图跑 FlowEdit**——
单样本内全局 attention 使"九格同一实例"由 FLUX 图像先验直接执行
（B3 Anchor K/V 是其极弱偏置版本：单向/2 block/β≤0.4，其失败不外推到此）。
不需要 VGGT/共识/任何本项目机制，一次单图运行。

### 设计

1. **输入构造**：用 `mv_edits_bear.yaml` 的同 9 帧（顺序固定 view 0–8 按行排），
   每视角下采样到 368×496，拼 3×3 grid = 1104×1488（≈1.6MP，FLUX 上限内）。
   存 grid 源图供复现。
2. **单图 FlowEdit**：标准 FLUX 单图路径（同 `FLUX_exp.yaml` 参数族：T=28、
   n_max=24、src guidance 1.5 / tar 5.5），seed 10。prompt 预注册两个变体
   （最多两个，无 prompt 调参轮）：
   - P1：源 "a 3x3 grid of nine photographs of a stone bear statue …"（按
     dataset 源 prompt 改写）→ 目标同构狮子版；
   - P2（仅当 P1 退化，如模型把 grid 当单场景）：不提 grid，直接用原
     源/目标 prompt。
3. **评估**：切 9 crop → 双线性上采样到 736×992 → 测 CLIP-Dir / FG-Mode /
   DINO-Inst / Lion-count（Ph/Edit-Ph 跳过：地板主导 + 分辨率错配）。
   **尺度锚**：先对源 grid 的 9 个 crop 测 DINO-Inst，应 ≈ 全分辨率源图的
   0.8876——不匹配则跨分辨率不可比，结果需注明。
4. **预注册判读**（写 ledger 后停，无调参轮）：
   - **显效**：Lion ≥ 8/9 且 DINO-Inst ≥ 0.845 且目检同一实例 → 联合漂移
     假设验证，研究弧线重开：两段式方法（grid 定身份 + 逐视角全分辨率
     refinement，复用 RoMa/early-consensus 资产），追加 seeds {20,30} 确认；
   - **部分显效**：DINO-Inst ≥ 0.845 但 Lion 7/9，或反之 → 记录，回 Conductor；
   - **无效** → 第八格证伪：单样本联合 attention 在此分辨率下也不够，
     "必须 video/多视角先验"成为穷举结论，analysis 文章更硬。

## 3k. G1 — Grid 布局锁定：RePaint gutter 冻结（2026-07-03，Conductor 定向）

### 背景

G0 验证联合漂移假设（seed 10：9/9 同一实例，DINO 0.8607，全项目首次），但
P1 布局 seed 脆弱（seeds 20/30 重排 3×3→4×4），且 Conductor 目检发现重排 seed
还伴随**格内背景漂移**（源背景被替换成溪流场景——源保持在 grid 尺度失效）。
G1 用硬结构约束锁布局，并观测背景漂移是否随之消失。

### 设计

1. **带 gutter 的源 grid**：9 帧同 G0（368×496，行序），格间插 16px 白色
   gutter，画布 ≈1136×1520。存盘供复现。
2. **RePaint gutter 冻结**（复用 B5 的 `_apply_repaint`，机器已测）：
   mask = gutter 格架（含外边框），condition = 源 grid 本身——整条轨迹
   gutter 像素钉死在源值，重排在结构上不可能。
3. prompt = G0 P1 + "…separated by thin white borders"。其余参数同 G0
   （T=28、n_max=24、guidance 1.5/5.5）。
4. seeds {10, 20, 30} 三次运行（20/30 是 G0 的失败 seed，是主要考点）。

### 预注册判读（写 ledger 后停，无调参轮）

- **布局**：3/3 seed 保持 3×3（gutter 完整性检测 + 目检）——这是 G1 的
  主判据；
- **质量**：每 seed Lion ≥ 8/9；seed 10 DINO-Inst ≥ 0.845（同 G0 尺度锚
  协议）；
- **背景**：目检 + 记录格内背景是否保留源内容（seed 20/30 重点）；
  若布局锁住但背景仍漂移，如实记录为独立问题（候选旋钮 n_max/guidance，
  本轮不动）。
- 全过 → 两段式方法的 Stage 1（身份 grid）成立，下一步 G2（逐视角全
  分辨率 refinement）规格由 Conductor 出；
- 布局仍破 → gutter 冻结不足，回 Conductor（候选：更宽 gutter / 降
  guidance / 降 n_max，均为设计决策）。

## 5. 交付物清单

- [ ] `mvflow/canonical.py` + 追加测试（全套测试通过，含原 38 项）
- [ ] `FlowEdit_utils.py` 注入点（旧路径完整保留）
- [ ] `MV_FLUX_canonical_exp.yaml`（+ Stage B/C 各一个 yaml）
- [ ] 每个 Stage 的 bear→lion 全量运行 + 四指标 + grid 图
- [ ] `.pipeline/memory/experiment_ledger.md` 逐 Stage 追加条目
- [ ] `docs/mv_flowedit_theory.md` 新增一节：canonical state-space consensus 推导
      （统一公式、与 §6 软惩罚 WLS 及 §8.2 硬共识极限的关系、gamma 消失的论证）

## 6. 执行纪律

- 每完成一个 Stage 就更新 ledger，再进入下一 Stage；不要跳步。
- 任何指标回退都如实记录，不要只报成功的配置。
- GPU 使用前先 `nvidia-smi` 确认空闲卡。
- 不改动旧实验配置文件，全部新方法走新 yaml + 新开关。
