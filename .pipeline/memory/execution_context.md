# Execution Context
_最后同步：2026-07-03T09:30:00+02:00_

## 当前任务

**ID:** 待分配（tasks.json 为空）
**标题:** 泛化战役 kickoff（方法已冻结）
**状态:** 待分配 / 待 Conductor kickoff
**详细说明:**
方法主体在 W2 冻结 = **early-consensus（VGGT-only）**：时序反转调度 α=[0,0.4,0.8,0.6,0.2,0]、t_escape=0.15 几何刷新、多 chart canonical 共识（ε=1e-2 lumped 预条件、LP 半径 0.25）。清过原三轴前沿逃逸证书。**不含** RoMa/transplant/AnchorKV/best-of-K。

下一步（per plan）：**泛化战役** — 首次实证 in-scope 声明（warp 一致/保形/外观编辑），用这套冻结配置。规模（标准 54 / 探路 4 / 全量 81 runs）到 kickoff 时与 Conductor 一起定。**避开实例级换物种**（bear→lion 已证不可达，作为 documented limitation）。

## 决策树（本轮实验，已完成）

```text
目标：同时获得 prompt coherence 与跨视角一致性
├── （已否决）软惩罚图加权：gamma/degree-norm/causal-ρτ/semantic gate/self-validate
│   └── 共同病根（§10.2）：源域几何 ≠ 目标域语义
└── canonical state-space consensus
    ├── Stage A/A′ [完成]：单/多 chart；B0 撤销 A′ 成功 → 收敛多 chart ≡ symmetric
    ├── Stage B（B1 目标域刷新）[证伪]：basin trap，源盆地钉死
    ├── B2 时序反转 [Pareto 支配 causal，证书差 Edit-Ph 0.0008]
    ├── B2.1 [完成]：seed 稳健证明差距在噪声带外；
    │   └── early-consensus 变体胜出 → **全程首个过三轴证书 → 冻结候选**
    ├── Stage C best-of-K [无选择信号]：模式分裂在视角内非轨迹间
    └── 实例级攻坚（补 DINO-Inst + Lion-count 后）：
        ├── B3 逃逸后 Anchor K/V [证伪]
        ├── B4 逃逸移植/盆地初始化 [证伪]
        ├── A0 视角 prompt [证伪，<8/9]
        ├── B5 顺序 warp 补全（RePaint 式）[证伪，含 SoTA RoMa 对应]
        └── W0/W1/W2 warp 审计 → 低通共识对 6–10px warp 稳健 → **VGGT-only 冻结**
```

**六重证伪**：实例级 bear→lion 经 symmetric-average / Anchor-K/V-broadcast(B3) / trajectory-selection(Stage C) / basin-init-transport(B4) / conditioning(A0) / sequential-warp-completion(B5) 均不可达。

## 最终评估配置

- Backbone：`black-forest-labs/FLUX.1-dev`，FP16。Docker `mv-flowedit:latest`，GPU（用前 `nvidia-smi`），HF 缓存 `/storage_local/kwang/hf_cache`，**不加 HF_HUB_OFFLINE**。
- FlowEdit：`T_steps=28`、`n_avg=1`、`n_min=0`、`n_max=24`、seed `10`。Guidance：source `1.5`、target `5.5`。
- Geometry：VGGT-1B，`518×518` joint prediction。
- **冻结方法配置**：`MV_FLUX_canonical_b21_earlyconsensus_exp.yaml`。`mv_canonical`：charts auto / max 4 / min_coverage 0.85 / min_link 0.05；`alpha_schedule [0.0,0.4,0.8,0.6,0.2,0.0]`；`radius_schedule [0.25]`；`eps 1e-2`；`geometry_refresh_at [0.15]`。
- 注入点：`FlowEditFLUX` Euler 更新**之后**，对积累位移 D=z_k−z₀ 做 canonical 修正（`state_projector`，空间 unpack→修正→repack）。
- Metrics：`evaluate_edits.py` 6 指标（Ph/Edit-Ph/CLIP-Dir/FG-Mode + DINO-Inst(`facebook/dinov2-base` FG patch pairwise cos) + Lion-count(CLIP zero-shot lion vs bear statue /9)）；CLIP=`openai/clip-vit-large-patch14`，eval 736×992；`make_grid.py` 出对比图。
- **诊断/审计工具（不进方法栈）**：`diagnose_coverage.py`、`diagnose_escape.py`、`diagnose_warp.py`（W0/W1）、`roma_match.py`（隔离 `/app/.romadeps`，dump .pt 到 `.pipeline/roma_cache`）、`run_sequential_completion.py`（B5 驱动）。

## 上下文积累诊断

- 复用现成原语：`mvflow/wls.py` `_warp`/`_warp_adjoint`、`mvflow/geometry.py` `_flow_between`/`build_edges`、`mvflow/frequency.py` `lowpass_fft`。
- **K=1 逐位一致**：多 chart 安全除法 β=S/T、`clamp(S,1)=S`、`x*1.0=x` 全 IEEE-exact → K=1 与 `CanonicalStateProjector` 逐位相同（`torch.equal` 单测）。`blend_flow` 在 cert 全 ≤thr 时返回 VGGT 逐位一致（单测）。改这些块务必保持该性质。
- **指标口径**：FG-Mode 在"大型猫科石雕"饱和/反转（越像熊反而越高）→ 实例级只信 Lion-count（诚实计量，平台 5/9）+ DINO-Inst（逃逸配置 < 源）。Ph/Edit-Ph 骑在 ~0.084 warp 噪声地板，只做 ±0.015 平手判断，勿用于方法排序。
- **warp 事实**：VGGT warp cycle 自洽 ~1px 但 SIFT/RoMa 真实对应误差 6–10px，低估 4–7 倍，结构性、集中在深度边；W2 实测低通共识（LP 半径 0.25，波长 ~8 latent px）对其稳健。
- **运行环境坑**：无 conda env 有完整栈；单测用 `~/miniconda3/envs/pwm/bin/python`（`python -m unittest tests.test_mvflow`，67 测试）或 Docker 内 unittest（容器无 pytest）；全量/评估必须 Docker。输出目录容器 root 所有 → grid 也在容器内跑。
- **RoMa 隔离**：deps（torch 2.12/numpy 2）会破坏主栈（numpy<2/torch 2.5）→ 装在 `/app/.romadeps`，`roma_outdoor(use_custom_corr=False, symmetric=False)`，作为独立匹配 pass dump .pt，主容器消费。
- 认知偏差：全图 Ph 被背景主导；单场景/单 seed/单 target 结论不能当一般规律；"一致性提高"可能只是"一致的熊"。
- 执行纪律：每 part 完成即更新 experiment_ledger 再继续；指标回退如实记录；GPU 用前 `nvidia-smi`；不改旧 yaml，新方法走新 yaml + 新开关；不进调参循环。

## 待处理的 Agent 反馈

- 无（agent_handoff.md 为空）。
