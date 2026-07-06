# Execution Context
_最后同步：2026-07-06T16:35:00Z_

## 当前任务

**ID:** 待分配（本轮为探针/诊断，未建正式 task）
**标题:** grid 编辑的跨视角对应诊断——语义 vs 几何，及其对位姿锁定路线的裁定
**状态:** 待分配（等待学术定位决策：几何注入 vs 结构性相位锁）
**详细说明:**
量化"编辑器自身注意力能否作跨视角几何对应场"。已完成 VGGT（特征/显式warp/注意力）与 FLUX（联合注意力）对 RoMa 几何 GT 的对应精度诊断，结论：FLUX 注意力是语义对应（左右镜像混叠、~50% gross），不能单独作几何位姿锁；VGGT 显式 warp 才是几何准确源。下一步待用户定调后转入方法原型或论文 motivation。

## 决策树（本轮实验）
- **对应来源三分**：几何（VGGT 显式 warp ≈ RoMa，PCK@.05=1.0）／几何隐含（VGGT 注意力 mid-block 13–15，PCK@.05≈0.85）／语义（FLUX 联合注意力 block 18，PCK@.05≈0.25 且 44–55% gross）。
- **层深依赖相反**：VGGT 对应在中层 global block（geometry encoder 在任务头前解出对应）；FLUX 对应最"清晰"在末层 double block 18，但只是语义清晰、几何不准（generative denoiser 末层固化语义）。
- **可视化读法**：单一共享色标 + alpha 会误导（block 23 看似头部局部实为弥散实例注意力）；须用 `--pernorm`（逐视角归一 + argmax 峰标记）或直接对 RoMa GT 做 argmax-EE/PCK。
- **裁定**：编辑器自身注意力做几何位姿锁 → 证伪。位姿一致性须外源几何（VGGT warp/RoMa）或结构约束（相位锁）。

## 最终评估配置
- **SOTA grid（WaveLock J=5）**：
  `docker run --gpus '"device=2"' --rm -v /storage_local/kwang/repos/mv-flowedit:/app -v /storage_local/kwang/repos/PPD-examples:/ppd -v /storage_local/kwang/hf_cache:/hf_cache -e HF_HOME=/hf_cache -e PPD_EXAMPLES_PATH=/ppd -w /app mv-flowedit-wave python run_script.py --exp_yaml MV_FLUX_grid_wavelock_exp.yaml --wavelet-cutoff 0.03125 --seed 40 --device_number 0`（YAML 内 `J: 5`）。
- **对应诊断（本轮）**（GPU 现全空闲，device=0）：
  - VGGT：`... mv-flowedit-wave python diagnose_correspondence_batch.py --pairs 4-3,0-4,0-6`；`python diagnose_attention_correspondence.py --pairs 4-3,0-4,0-6`
  - FLUX：`... -v /storage_local/kwang/hf_cache:/hf_cache -e HF_HOME=/hf_cache python visualize_flux_attention.py --m 0 --blocks 3 6 9 12 15 18`；`python diagnose_flux_attention_correspondence.py --pairs 4-3,0-4,0-6`
  - 图输出：`.pipeline/docs/vggt_attn/`、`.pipeline/docs/flux_attn/`（容器以 root 建目录）。

## 上下文积累诊断
- **HF cache 必须挂 `/storage_local/kwang/hf_cache` 为 HF_HOME**；FLUX.1-dev 是 gated repo。
- **`.pipeline/correspondence` 被容器建为 root 属主**，本地写入受阻；结果文档改写到 `.pipeline/docs/`（kwang 属主）。
- **FLUX 注意力 hook 陷阱**：自定义 processor 必须是**类**且 `__call__` 显式声明 `image_rotary_emb=None`，否则 diffusers 按签名过滤掉 `image_rotary_emb`，RoPE 被静默丢弃（自查症状：self-cell mass 异常偏低、结果无意义）。`apply_rope` 在 `diffusers.models.attention_processor`（非 transformer_flux）。
- **FLUX 几何常量**：`vae_scale_factor=16`；grid 1488×1104 → 潜在 138×186 → token 网格 69×93，每 cell 23×31 token；文本 512 token 在联合序列前段。`orig_h = x0.shape[2]*vae_scale_factor//2`。
- **VGGT aggregator**：输出 24 元 list，非 None 于 block [4,11,17,23]，各 (B,S,1374,C)，patch_start_idx=5 → 37×37 patch；global attention 在 (B, S·P, C) 上做，query token in frame m 可 attend 全帧。
- **RoMa GT**：`.pipeline/roma_cache/roma_{m}_{n}.pt`，flow(2,H,W) m→n，eval_size≈(736,992)，与 cell 长宽比一致，归一化坐标可直接比对。
- **独立视角编辑的局限**：DINO-Inst=0.7513、FG-Mode=0.8197，3D 一致性崩溃，反证 grid 约束必要。

## 待处理的 Agent 反馈
无未处理交接。agent_handoff.md 已记录本轮 Survey S2 与对应诊断三连的完整结论与 TODO（镜像位置加固、FLUX 逐 block PCK 全扫、part-specificity、sigma 鲁棒性）。
