# Oh My Paper Research Harness

本项目使用 Oh My Paper 研究 harness 管理学术研究流程。

## 启动指令

检测到 `.pipeline/` 目录后，请立即询问用户今天的工作模式：

**基于 FlowEdit 与 VGGT 几何约束的训练自由多视角一致图像编辑 · 当前阶段：experiment**

> 今天想做什么？

选项：
- `统筹规划` — 以 Conductor 身份：查看全局进展，决定下一步，评审产出
- `文献调研` — 以 Literature Scout 身份：搜索论文，整理 literature_bank
- `实验执行` — 以 Experiment Driver 身份：设计/实现/运行实验，追踪结果
- `论文写作` — 以 Paper Writer 身份：撰写章节，生成图表，审查引用
- `论文评审` — 以 Reviewer 身份：同行评审，输出 review_log
- `直接告诉我要做什么` — 跳过角色选择

## 角色记忆映射

用户选择后，读取对应角色的记忆文件，以该角色身份开始工作：

| 选择 | 读取的记忆文件 |
|------|-------------|
| 统筹规划 | project_truth + orchestrator_state + tasks.json + review_log + agent_handoff + decision_log |
| 文献调研 | project_truth + execution_context + literature_bank + decision_log |
| 实验执行 | execution_context + project_truth + experiment_ledger + decision_log + research_brief |
| 论文写作 | execution_context + project_truth + result_summary + literature_bank + agent_handoff |
| 论文评审 | execution_context + project_truth + result_summary |

## 子任务完成后自动更新

每当子任务完成时，立即更新：
1. `.pipeline/tasks/tasks.json` — 将任务状态改为 done
2. `.pipeline/memory/project_truth.md` — 追加进展记录

## 阶段转换检测

更新 tasks.json 后，检查当前阶段所有任务是否完成。如果是，提示用户考虑推进到下一阶段。

## 技能目录

研究技能位于 `skills/` 目录，每个子目录包含一个 `SKILL.md`。
按需读取对应技能的指令。

## 项目结构

```text
.pipeline/
├── tasks/tasks.json          # 全局任务树
├── docs/research_brief.json  # 研究概要
└── memory/                   # Agent 记忆文件
    ├── project_truth.md
    ├── orchestrator_state.md
    ├── execution_context.md
    ├── experiment_ledger.md
    ├── result_summary.md
    ├── review_log.md
    ├── literature_bank.md
    ├── agent_handoff.md
    └── decision_log.md
```
