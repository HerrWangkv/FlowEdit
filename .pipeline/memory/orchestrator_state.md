# Orchestrator State
_最后同步：2026-07-03T09:30:00+02:00_

## 全局进度看板

| 阶段 | 状态 | 完成/总计 | 备注 |
|------|------|----------|------|
| Survey | 部分完成 | — | 吸收 FlowEdit/ChordEdit/VGGT/RoMa 实现；literature bank 为空 |
| Ideation | done（本轮） | — | canonical state-space consensus 统一重构确立 |
| Experiment | active | 0/0 登记 | **方法冻结 = early-consensus（VGGT-only）**；六重证伪完成；下一步泛化战役 |
| Publication | pending | — | theory doc §12 canonical 推导完成；无论文结构 |

任务树状态：`tasks.json` 仍为空（0/0），真实进展记录在 experiment_ledger（顶部 W2）与 decision_log。

## 当前活跃任务

- **无 in-progress 任务**。方法主体已在 W2 冻结（early-consensus，VGGT-only）。
- **下一步（待 Conductor kickoff）：泛化战役** — 首次实证 in-scope 声明（warp 一致/保形/外观编辑），用冻结的 VGGT-only early-consensus 配置。规模（标准 54 / 探路 4 / 全量 81 runs）到 kickoff 时与 Conductor 一起定。

## 最近完成（最近5条）

1. [2026-07-03] **W2 RoMa 共识边探针 → 方法冻结**：单变量换 chart flow 为 RoMa（cert>0.5），trust 权重不变。结果未过升级门槛（DINO +0.0035、FG −0.0035、CLIP-Dir −0.0011，无一 ≥0.01）→ 低通共识对 6–10px warp 误差稳健 → **VGGT-only 冻结**。
2. [2026-07-03] **W1 RoMa 稠密审计 + 精确-warp B5 重测**：RoMa 稠密真值确认 trust 区内 6–10px 结构性误差（cycle 低估 4–7 倍）；B5 用 RoMa 条件重测 Lion 7→8/9 过主判据，但 DINO-Inst 0.766<0.835 败第二判据 → 实例身份失败在精确 warp 下存活，范式证伪硬化（排除 warp 混杂）。
3. [2026-07-03] **W0 VGGT warp 审计**（纯只读）：初判"地板是物理非几何"被用户目检推翻 → 修正为 trust 区内 ~7px（局部≥10px）系统性错位 + 深度边拖影；B5 从"证伪"降级"混杂"待 W1 重测。
4. [2026-07-03] **A0 + B5**：视角 prompt（顽固视角 {0,3,6,8}）未过 8/9；B5 顺序 warp 补全（RePaint 式）VGGT 条件下 Lion 平台，DINO 未达 → 双范式均证伪。
5. [2026-07-03] **A0(实例指标) + B4**：加 DINO-Inst + Lion-count；确证 FG-Mode 实例盲区（逃逸配置 DINO < 源）；B4 逃逸移植（盆地初始化）未达 8/9 → 证伪。

（更早：B3 逃逸后 Anchor K/V 证伪；B2.1 seed 稳健 + early-consensus 胜出；B2 时序反转 Pareto 支配 causal；Stage C 无选择信号；B1 basin trap；B0 撤销 A′。全部见 ledger。）

## 决策点

1. **泛化战役规模**：标准 54 / 探路 4 / 全量 81 runs 三选一（kickoff 时定）。
2. **场景/target 集合**：泛化战役用哪些额外场景 + target edits（in-scope: warp 一致/保形/外观），需 Conductor 指定。
3. **limitation 写法**：bear→lion 实例级不可达作为诊断案例写进论文的方式（六重证伪 + 双范式 + W1/W2 warp 稳健性）。
4. pending 指标的旧消融（norm-causal/semantic-gate/global/temporal）是否补录数值——建议正式对比表时再补。
5. `tasks.json` 结构化任务树是否补建（当前全靠 ledger 追踪）。

## 下一步建议

1. **启动泛化战役**：用冻结的 `MV_FLUX_canonical_b21_earlyconsensus_exp.yaml`（VGGT-only），先跑探路规模（4 runs）验证 in-scope 声明，再定标准/全量。
2. 泛化前先与 Conductor 确认场景集合与 target 列表（warp 一致/保形/外观编辑，避开实例级换物种）。
3. limitation 章节素材已齐（六重证伪表 + W1/W2 warp 分析），可与实验并行起草。
4. 择机补建 tasks.json；泛化战役是补建结构化任务树的自然契机。
