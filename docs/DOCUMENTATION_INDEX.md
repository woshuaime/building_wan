# 文档分工与专题索引

同一事实以负责它的文档为准。实验参数和逐栋结果在正式报告中写一次，其他页面用一句结论和相对链接指向它。中断与恢复均保留，后续结论用带日期的补记说明。

## 根目录长期文档

| 页面 | 回答的问题 | 更新方式 |
| --- | --- | --- |
| [README](../README.md) | 怎样开始、上传、看结果和下载 | 工作流或主线变化时改顶部 |
| [PROJECT_CONTEXT](../PROJECT_CONTEXT.md) | 当前问题、已证实的结论、下一步 | 实验阶段变化时更新现状与证据 |
| [EXPERIMENTS](../EXPERIMENTS.md) | 哪些实验真正做过、执行到哪里 | 每组登记身份、完成量、终态和报告链接 |
| [TRAINING](../TRAINING.md) | 如何核查、启动、恢复和排错 | 只列仍适用的程序、参数边界与检查方法 |
| [SESSION_HANDOFF](../SESSION_HANDOFF.md) | 换人或换会话要核对什么 | 记录待办、授权、已知风险和正在运行的身份 |
| [AGENTS](../AGENTS.md) | 接手、数据保护和提交有哪些规则 | 只在规则改变时更新 |

六份文档的顶部承担当前入口，历史正文保留在原文件内。新事件追加日期和本页相关变化。过期路径按[迁移表](PROJECT_STRUCTURE.md)查找，已结束的任务不凭旧命令重新执行。

## 研究与操作

| 入口 | 用途 |
| --- | --- |
| [实验索引](../experiments/README.md) · [新实验模板](../experiments/_template/README.md) | 研究边界、脚本、运行身份和结果发布 |
| [正式报告](reports/README.md) · [原始运行](../runs/README.md) | 评价、失败证据、实际结果与运行路径 |
| [公共脚本](../scripts/README.md) · [固定配置](../configs/README.md) | 跨实验工具、测试与数据划分 |
| [数据接收](BUILDINGFILLER_P01_VACE_HANDOFF.md) · [P01 执行](VACE_P01_EXECUTION.md) · [两栋 LoRA](VACE_P04_P06_LORA_SMOKE.md) | 早期 BuildingFiller 方案及固定条件 |
| [原生稳定性](NATIVE_STABILITY_20261014.md) · [历史审计](PROJECT_AUDIT_20261014.md) | 分析旧 T2V 的崩溃与证据局限 |
| [可选工具说明](CLAUDE_WORKER.md) | 外部工具的配置与边界 |

## 保留的历史材料

[项目迁移](PROJECT_CONTEXT.md)、[实验模板](EXPERIMENTS.md)、[旧交接](HANDOFF.md)和[进度记录](PROGRESS.md)保留早期正文。后续交接写入根目录对应文件。`docs/history/`、旧备份与已封存的实验材料用于追溯，未随当前目录规则改写。
