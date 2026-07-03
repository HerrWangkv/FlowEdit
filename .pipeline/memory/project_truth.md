# Project Truth
_最后同步：2026-07-03T09:30:00+02:00_

## 研究主题

基于 FlowEdit 与 VGGT 几何约束的训练自由多视角一致图像编辑。

## 当前阶段

experiment — canonical consensus 计划的**方法主体已冻结**（early-consensus，VGGT-only）；实例级 bear→lion 换物种被证明**不可达**（范式完备 + warp 精度无关），作为 documented limitation。下一步 = **泛化战役**（首次实证 in-scope 声明）。tasks.json 仍为空；真实进展见 experiment_ledger.md（顶部 W2 条目）。

## 已确认决策

- [~2026-06] 运行时几何改为 VGGT-only 联合预测（深度/相机/confidence），不用 GT 相机/光流。
- 保留 FlowEdit 逐时间步差分速度场；`gamma=0`/`alpha=0` 必须精确退化为原始 FlowEdit（有单测）。
- Anchor K/V、causal、semantic-gate、self-validate、temporal-prototype 全保留为消融基线。
- [2026-07-02] 放弃 causal gamma 标定 → **canonical state-space consensus**：直接参数化 warp-consistent 子空间（canonical 低频编辑场），约束对象改为积累状态位移 D=z−z₀，只剩 α + LP 半径两个旋钮。
- [2026-07-02] Stage A 复盘：FG-Mode 未达标病因是**约束图断裂**（覆盖率双峰），非机制弱 → 新增 §2b 多 chart 连通覆盖。
- [2026-07-02] **B0 撤销 A′ 成功**：A′ 数字是 solver 假象；修复（lumped 预条件 + ε=1e-2）后收敛多 chart CLIP-Dir 0.1699 ≡ symmetric——**源域共识 Pareto 前沿对重参数化不变**。主判据升级为"前沿逃逸证书"（CLIP-Dir≥0.2025 ∧ FG-Mode≥0.83 ∧ Edit-Ph≤0.095）。
- [2026-07-02] B1 目标域几何刷新失败于 **basin trap**；因果链指向共识**时机**非刷新机制 → 打 B2 时序反转（先逃逸后共识）+ Stage C。
- [2026-07-02] **B2 t=0.2 严格 Pareto 支配 causal**，但证书仅差 Edit-Ph 0.0008；Stage C best-of-K 无选择信号（模式分裂在视角内非轨迹间）。
- [2026-07-03] **B2.1**：seed 稳健性证明 0.0008 差距不在噪声带（Edit-Ph 全 seed >0.095）；有界修正 3 变体中 **early-consensus（t_escape=0.15）胜出——全程首个过三轴证书的配置**。
- [2026-07-03] 用户目检指出证书有**实例级盲区**（FG-Mode 在"大型猫科石雕"饱和）→ 补 DINO-Inst + Lion-count 指标；B3（逃逸后 Anchor K/V）、B4（逃逸移植）、A0（视角 prompt）、B5（顺序 warp 补全）逐一攻实例一致性，**全部证伪**（六重证伪）。
- [2026-07-03] **W0/W1/W2 warp 审计**：VGGT warp 在 trust 区内有 6–10px 结构性误差（RoMa 稠密真值确认，cycle 自洽低估 4–7 倍）；但 **W2 实测低通共识对该误差稳健**（换 RoMa 对应几乎不动结果）。
- [2026-07-03] **方法冻结 = early-consensus（VGGT-only）**；RoMa 只做审计工具、不进方法栈。

## 阶段进展摘要

### Survey
- 复用 ChordEdit 的 warp-WLS/adjoint-CG/评估定义；FlowEdit/ChordEdit/Annealed MV/canonical 整理进 `docs/mv_flowedit_theory.md`（§12 canonical 推导）。W1 引入 RoMa（`romatch`）作为稠密对照匹配器。正式 literature bank 仍空。

### Ideation
- 统一重构（§10.2 病根：源域几何一致性 ≠ 目标域语义一致性）：编辑 = canonical 低频位移场（跨视角硬一致、跨时间持久）+ 每视角自由高频。
- 攻实例级一致性的两个范式均已穷尽：**联合演化+耦合**（平均/K-V广播/轨迹选择/盆地移植/conditioning）与**顺序补全**（B5，含 SoTA RoMa 对应）——都造不出一头连贯的狮子。

### Experiment
- **方法冻结**：early-consensus（VGGT-only 几何 + 时序反转调度 α=[0,0.4,0.8,0.6,0.2,0] + t_escape=0.15 刷新 + 多 chart canonical 共识 ε=1e-2 lumped 预条件），清过原三轴前沿逃逸证书。
- **限制结论（铁案）**：实例级跨视角 bear→lion 在 training-free FLUX 上不可达，两个范式 + SoTA 对应都失败；Lion-count 天花板 5–6/9，"一头连贯的狮子"不可得。声明范围收缩为 warp 一致/保形/外观编辑，bear→lion 作为标定失败边界的诊断案例。
- 交付代码：`mvflow/canonical.py`（单/多 chart 投影器 + select_charts + transplant + blend_flow）、`FlowEdit_utils.py`（注入点 + per-view prompt + RePaint + best-of-K）、`run_script.py`、`run_sequential_completion.py`、`evaluate_edits.py`（6 指标）、`diagnose_coverage.py`、`diagnose_escape.py`、`diagnose_warp.py`、`roma_match.py`、`make_grid.py`；67 单测全过。

### Publication
- theory doc §12 canonical 推导完成；尚无论文结构。W0–W2 可写成"warp 精度是像素级传播瓶颈但低通共识对其稳健"一节；六重证伪 + 双范式 limitation 是核心叙事。

## 当前最佳实验结果

自建 `evaluate_edits.py`（6 指标），bear→stone-lion，9 views，seed 10：

| 配置 | Ph↓ | Edit-Ph↓ | CLIP-Dir↑ | FG-Mode↑ | DINO-Inst↑ | Lion/9↑ |
|---|---:|---:|---:|---:|---:|---:|
| Symmetric（源域基线）| 0.0876 | 0.0881 | 0.1701 | 0.8564 | 0.8761 | 3/9 |
| WP（收敛多 chart）| 0.0902 | 0.0906 | 0.1699 | 0.8514 | 0.8534 | 4/9 |
| B2 t=0.2 | 0.0955 | 0.0958 | 0.2679 | 0.8410 | 0.8338 | 5/9 |
| **early-consensus（冻结方法）** | 0.0922 | 0.0927 | **0.2349** | **0.8475** | **0.8346** | 5/9 |
| B5-RoMa（顺序补全，证伪）| 0.0840 | 0.0843 | 0.2563 | 0.8213 | 0.7662 | 8/9\* |
| W2（RoMa 共识，未升级）| 0.0932 | 0.0937 | 0.2535 | 0.8440 | 0.8381 | 5/9 |

\* B5-RoMa Lion 8/9 过主判据但 DINO-Inst 0.766 败第二判据（8 头不同的狮子，非一头）。

- **前沿逃逸证书**（CLIP-Dir≥0.2025 ∧ FG-Mode≥0.83 ∧ Edit-Ph≤0.095）：early-consensus seed 10 通过（首个）；但 B2.1 seed 稳健性显示 Edit-Ph 门槛在噪声带外。
- **W0/W1 校正**：Ph/Edit-Ph 落在 ~0.084 warp 噪声地板内（±0.015 视为平手），以语义(CLIP-Dir/Lion-count) + 实例(DINO-Inst) 为准。
- 顽固视角 {0,3,6,8}（欠定侧后视角），Lion-count 平台 5/9；实例身份是残余瓶颈。

## 方向调整记录

- [~2026-06] 光流+GT geometry → VGGT-only。
- [2026-07-02] gamma 标定 → canonical state-space consensus 三阶段计划。
- [2026-07-02] Stage A 复盘 → §2b 多 chart（A′）；B0 撤销 A′ 成功 → Stage B 唯一出路。
- [2026-07-02] B1 basin trap → B2 时序反转 + Stage C。
- [2026-07-03] 证书实例级盲区 → 补 DINO/Lion 指标 + B3/B4/A0/B5 攻实例一致性（全证伪）。
- [2026-07-03] W0 warp 审计 → W1 目检修正（B5 降级"混杂"）→ W1 RoMa 重测（证伪硬化）→ W2 共识稳健性实测 → **方法冻结 VGGT-only**。

## 风险 / 阻塞项

- **核心 limitation 已定案**：实例级 bear→lion 不可达（training-free FLUX，双范式）；这是结论不是阻塞。
- **泛化性未验证**：全部结论单场景/单 seed/单 target；泛化战役是下一步的核心。
- **Ph/Edit-Ph 不可靠**：骑在 6–10px warp 噪声地板上，只做平手判断，勿用于方法排序。
- trust gate 用 cycle 自洽（≠对应准确性），认证了 6–10px 偏差的 warp；若未来 warp 精度成为 load-bearing 需重校。
- 自建 evaluator 的 CLIP/DINO 尺度与旧脚本不同，只在同一 evaluator 内相对比较。
- tasks.json 仍为空；结构化任务树未建（进展全靠 ledger 追踪）。
- RoMa 依赖（torch 2.12/numpy 2）与主栈冲突，必须走隔离匹配进程 `/app/.romadeps` + cache，不得污染主容器。
