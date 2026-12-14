# 原始运行与复核材料

浏览和下载请看 [outputs/](../outputs/)。本目录用于查找原始预测、指标、配置、状态与失败证据。交付清单集中在 `runs/deliveries/`，按结果目录名查找。新实验的清单也可放入各自的运行目录。

| 任务 | 原始位置 | 查什么 |
| --- | --- | --- |
| MeasDiff3D-A1 | [A1_881](../MeasDiff3D/A1/MeasDiff3D_A1_Server_Package_v1/runs/A1_881/) | `STATUS.json`、`SUMMARY.json`、`snapshots/step_000400/`、全部 16 个检查点和原归档 |
| MeasDiff3D-A | [A_881](../MeasDiff3D/A_881_eebaf483fdd0/runs/A_881/) | `status/export.json`、`recovery/881/reconstruction.json` 与部分结果包 |
| 网格补全 | [两轮训练与验证](pointcloud_vace/mesh_depth_repair/run_20261130_024021/) | `evaluation/`、`comparisons/`、`recovery/`、`third_epoch_decision.json` |
| 点云与视频 | [pointcloud_vace](pointcloud_vace/) | 原始预测、对照及各分支报告 |
| VACE | [Rev1](ComplexSingleOrbit_Rev1_Pilot_20261022/) · [其他对照](vace/) | 原始分组与成片。四组 Complex12 已移除完整恢复状态，旧恢复脚本不用于日常查看 |
| 早期 T2V | [保留结果](validation/validation_all_single_orbit/) | Base 与五个阶段。原始评估表保留完整历史计数 |

运行中的 `logs`、`weights`、`latents` 或 `checkpoints` 等入口可能是相对链接。若要下载，优先使用结果目录内的实体文件。原运行报告和 JSON 中存在迁移前的绝对路径，请按[路径对照与清理表](../docs/PROJECT_STRUCTURE.md)查找。
