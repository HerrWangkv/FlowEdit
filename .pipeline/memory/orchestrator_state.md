# Orchestrator State
_最后同步：2026-07-06T16:35:00Z_

## 全局进度看板

| 阶段 | 状态 | 完成/总计 | 备注 |
|------|------|----------|------|
| Survey | done | 2/2 | S1 warp-free（8 篇）；S2 注意力对应/MV编辑/flow频域（+19 篇，共27），gap_matrix v2 |
| Ideation | active | — | 注意力对应假说本轮部分证伪；定位收敛为"语义/几何分离诊断 + 几何注入 或 结构性相位锁" |
| Experiment | active | 6/7 | tasks.json：G2.3 pending；本轮完成对应诊断三连（未登记为正式 task） |
| Publication | pending | 0/0 | 无论文结构 |

## 当前活跃任务
tasks.json 中无 status=in-progress 项。本轮实际进行的是 Survey S2 + 对应/注意力诊断（探针性质，未建正式 task）。
- G2.3（Ablation and seed robustness）仍 pending，但方向已转，暂不激活。

## 最近完成任务（最近5条）
- [本轮] Survey S2 + 对应诊断三连（VGGT warp/feature/attention + FLUX attention vs RoMa）— done 2026-07-06
- G4-velhp Borderless grid + velocity high-pass（含 WaveLock J=5 SOTA）— done 2026-07-06
- G2.2 Identity-preserving native-resolution refinement — done 2026-07-03
- G2.1 Camera and pose endpoint-guidance probe — done 2026-07-03
- G2.0 Reward separability and GT-camera audit — done 2026-07-03

## 决策点
1. **学术定位二选一（最核心）**：
   - 路线 A：**几何注入** — 用 VGGT 显式 warp（≈RoMa 精度）消歧 FLUX 语义注意力，修位姿保身份。
   - 路线 B：**结构性相位锁** — WaveLock J=5 SOTA，本轮诊断已补上"为何必要"（FLUX 注意力语义化、不能做几何锁）的因果论证。
   - 两者可合并为一篇："诊断 grid 编辑的语义/几何对应分离 → 用几何先验或结构约束修位姿"。
2. **是否加固镜像混叠主张**：确认 FLUX gross 误差是否具体落在镜像位置（逐视角对称轴），以坐实"语义混叠"叙事。
3. **跨场景复现**：任何主张须冻结管线在 2–3 新场景验证（反过拟合政策）。

## 下一步建议
先在路线 A / 路线 B 之间定调（这决定论文主线）。若倾向把两者合并成一个"语义vs几何对应"叙事，则下一步实验为：
- （加固）镜像位置量化 + FLUX 注意力逐 double-block 的 PCK 全扫；
- （方法）VGGT-warp 消歧的 FLUX 注意力位姿锁 原型，或直接以 WaveLock J=5 为主、用本轮诊断补 motivation；
- 冻结管线迁移到新场景。
产出工具已就位：`visualize_vggt_attention.py`、`diagnose_attention_correspondence.py`、`visualize_flux_attention.py`、`diagnose_flux_attention_correspondence.py`、`diagnose_correspondence[_batch].py`。
